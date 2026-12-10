import json

import httpx
import pytest

from research_agent.api_usage import collect_api_usage
from research_agent.config import Settings
from research_agent.providers.search import ProviderError, SearchProvider, public_url


async def test_deepseek_documented_wire_format():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith("search"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Paper",
                            "url": "https://arxiv.org/abs/1",
                            "summary": "Evidence",
                            "content": "",
                            "date": "2026-01-01",
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"title": "Paper", "content": "# Full text"})

    provider = SearchProvider(
        Settings(_env_file=None, deepseek_api_key="test-secret"), httpx.MockTransport(handler)
    )
    with collect_api_usage() as search_usage:
        result = await provider.search("ECG self-supervised learning")
    assert result[0]["text"] == "Evidence"
    assert search_usage["deepseek.search"]["billable_requests"] == 1
    assert requests[0].url.path == "/v1/tools/search"
    assert requests[0].headers["Authorization"] == "Bearer test-secret"
    assert json.loads(requests[0].content) == {
        "query": "ECG self-supervised learning",
        "count": 8,
        "need_content": True,
    }
    with collect_api_usage() as fetch_usage:
        fetched = await provider.fetch("https://arxiv.org/html/1234")
    assert fetched["text"] == "# Full text"
    assert fetch_usage["deepseek.fetch"]["billable_requests"] == 1
    assert requests[1].url.path == "/v1/tools/fetch"
    assert json.loads(requests[1].content) == {"url": "https://arxiv.org/html/1234"}


async def test_retry_is_bounded_and_secrets_not_disclosed(monkeypatch):
    count = 0

    async def no_delay(_):
        pass

    def handler(request):
        nonlocal count
        count += 1
        return httpx.Response(503, text="credential=test-secret")

    monkeypatch.setattr("research_agent.providers.search.asyncio.sleep", no_delay)
    provider = SearchProvider(
        Settings(_env_file=None, deepseek_api_key="test-secret"), httpx.MockTransport(handler)
    )
    with collect_api_usage() as usage, pytest.raises(ProviderError) as error:
        await provider.search("valid")
    assert count == 2
    assert usage["deepseek.search"] == {"attempts": 2, "responses": 2}
    assert "test-secret" not in str(error.value)


async def test_tavily_uses_basic_by_default_and_tracks_advanced_separately():
    depths = []

    def handler(request):
        depths.append(json.loads(request.content)["search_depth"])
        return httpx.Response(200, json={"results": []})

    provider = SearchProvider(
        Settings(_env_file=None, tavily_api_key="test"), httpx.MockTransport(handler),
    )
    with collect_api_usage() as usage:
        await provider.tavily("first")
        await provider.tavily("second", depth="advanced")
    assert depths == ["basic", "advanced"]
    assert usage["tavily.search.basic"]["successes"] == 1
    assert usage["tavily.search.advanced"]["successes"] == 1


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost",
        "http://127.0.0.1/a",
        "http://10.1.2.3",
        "http://169.254.169.254/latest",
        "file:///etc/passwd",
        "https://u:p@example.org",
        "https://foo.internal",
        "http://[::1]",
    ],
)
def test_fetch_rejects_private_or_credential_urls(url):
    with pytest.raises(ValueError):
        public_url(url)


async def test_arxiv_metadata_does_not_assert_acceptance():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"><entry><id>http://arxiv.org/abs/2601.12345v1</id><title>Example Paper</title><summary>Research abstract</summary><published>2026-01-01</published><author><name>A Researcher</name></author><arxiv:doi>10.1234/test</arxiv:doi></entry></feed>"""
    provider = SearchProvider(
        Settings(_env_file=None), httpx.MockTransport(lambda request: httpx.Response(200, text=xml))
    )
    result = await provider.arxiv("all:ECG")
    assert result[0]["authors"] == ["A Researcher"]
    assert result[0]["doi"] == "10.1234/test"
    assert result[0]["url"].startswith("https:")
    assert "preprint" in result[0]["publication_status"]


async def test_search_limits_and_auth_errors_do_not_retry():
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        return httpx.Response(401)

    provider = SearchProvider(
        Settings(_env_file=None, deepseek_api_key="invalid"), httpx.MockTransport(handler)
    )
    with pytest.raises(ValueError):
        await provider.search("x" * 129)
    assert count == 0
    with pytest.raises(ProviderError):
        await provider.search("ECG")
    assert count == 1
