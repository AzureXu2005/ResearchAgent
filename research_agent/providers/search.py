"""Documented DeepSeek Search/Fetch and arXiv adapters."""

import asyncio
import ipaddress
from urllib.parse import urlparse

import httpx
from defusedxml.ElementTree import fromstring

from research_agent.api_usage import record_attempt, record_billable_request, record_response
from research_agent.config import Settings


class ProviderError(RuntimeError):
    """Safe, user-facing provider failure; never includes credentials or response bodies."""


def public_url(value: str) -> str:
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower().rstrip(".")
    if (
        len(value) > 8192
        or parsed.scheme not in {"https", "http"}
        or not host
        or parsed.username
        or parsed.password
        or host == "localhost"
        or host.endswith((".localhost", ".local", ".internal"))
        or "." not in host
    ):
        raise ValueError("只能抓取公开 HTTP(S) 网页。")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not address.is_global:
            raise ValueError("不能抓取本地或内网地址。")
    return value


class SearchProvider:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    async def _request(self, method: str, url: str, *, service: str, **kwargs) -> httpx.Response:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(35, connect=8),
            transport=self.transport,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            for attempt in range(2):
                try:
                    record_attempt(service)
                    response = await client.request(method, url, **kwargs)
                except (httpx.TimeoutException, httpx.NetworkError) as exc:
                    if attempt == 1:
                        raise ProviderError("检索服务暂时无法连接，请稍后重试。") from exc
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                record_response(service, response)
                if response.status_code in {429, 500, 502, 503, 504} and attempt < 1:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                if response.is_error or response.is_redirect:
                    raise ProviderError(f"检索服务返回 HTTP {response.status_code}。")
                if len(response.content) > 5_000_000:
                    raise ProviderError("检索服务响应过大。")
                return response
        raise ProviderError("检索服务没有返回结果。")

    def _auth(self) -> dict:
        if not self.settings.deepseek_api_key:
            raise ProviderError("请在 .env 配置 DEEPSEEK_API_KEY 后使用联网检索。")
        return {"Authorization": f"Bearer {self.settings.deepseek_api_key}"}

    async def search(self, query: str, count: int = 8) -> list[dict]:
        query = query.strip()
        if not 1 <= len(query) <= 128:
            raise ValueError("每个搜索式需为 1–128 个字符，请拆成多个角度分别搜索。")
        if not 1 <= count <= 50:
            raise ValueError("搜索条数需为 1–50。")
        response = await self._request(
            "POST",
            f"{self.settings.deepseek_base_url.rstrip('/')}/v1/tools/search",
            service="deepseek.search",
            headers=self._auth(),
            json={"query": query, "count": count, "need_content": True},
        )
        try:
            values = response.json()["results"]
            if not isinstance(values, list):
                raise ValueError
            if response.status_code == 200 and values:
                record_billable_request("deepseek.search")
            return [
                {
                    "title": str(v.get("title", "")),
                    "url": str(v["url"]),
                    "text": str(v.get("content") or v.get("summary") or v.get("snippet", ""))[
                        :12000
                    ],
                    "date": v.get("date"),
                    "provider": "deepseek",
                    "authority": v.get("authority"),
                }
                for v in values[:count]
                if isinstance(v, dict) and v.get("url")
            ]
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderError("DeepSeek Search 返回了无法解析的数据。") from exc

    async def fetch(self, url: str) -> dict:
        url = public_url(url)
        response = await self._request(
            "POST",
            f"{self.settings.deepseek_base_url.rstrip('/')}/v1/tools/fetch",
            service="deepseek.fetch",
            headers=self._auth(),
            json={"url": url},
        )
        try:
            result = response.json()
            content = result["content"]
            if response.status_code == 200 and isinstance(content, str) and content.strip():
                record_billable_request("deepseek.fetch")
            return {
                "url": url,
                "title": str(result.get("title", "")),
                "text": str(content),
                "provider": "deepseek_fetch",
            }
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderError("DeepSeek Fetch 返回了无法解析的数据。") from exc

    async def arxiv(self, query: str, count: int = 8) -> list[dict]:
        if not query.strip() or len(query) > 500 or not 1 <= count <= 25:
            raise ValueError("arXiv 搜索式需为 1–500 字符，结果数需为 1–25。")
        response = await self._request(
            "GET",
            "https://export.arxiv.org/api/query",
            service="arxiv.search",
            params={
                "search_query": query,
                "start": 0,
                "max_results": count,
                "sortBy": "relevance",
                "sortOrder": "descending",
            },
            headers={"User-Agent": "ResearchAgent/0.1 (academic literature discovery)"},
        )
        ns = {"a": "http://www.w3.org/2005/Atom", "r": "http://arxiv.org/schemas/atom"}
        try:
            root = fromstring(response.content)
            results = []
            for entry in root.findall("a:entry", ns):
                url = entry.findtext("a:id", "", ns)
                if "api/errors" in url:
                    raise ProviderError("arXiv 拒绝了此搜索式，请检查查询语法。")
                results.append(
                    {
                        "title": " ".join(entry.findtext("a:title", "", ns).split()),
                        "url": url.replace("http://arxiv.org", "https://arxiv.org"),
                        "text": entry.findtext("a:summary", "", ns)[:12000],
                        "date": entry.findtext("a:published", "", ns),
                        "authors": [
                            a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)
                        ],
                        "doi": entry.findtext("r:doi", "", ns),
                        "journal_ref": entry.findtext("r:journal_ref", "", ns),
                        "provider": "arxiv",
                        "publication_status": "preprint; venue requires verification",
                    }
                )
            return results
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("arXiv 返回了无法解析的数据。") from exc

    async def tavily(self, query: str, count: int = 8, *, depth: str = "basic") -> list[dict]:
        if not self.settings.tavily_api_key:
            raise ProviderError("Tavily 未配置，可使用 DeepSeek 或 arXiv。")
        if not query.strip() or len(query) > 400 or not 1 <= count <= 20:
            raise ValueError("Tavily 搜索式过长或结果数超限。")
        if depth not in {"basic", "advanced"}:
            raise ValueError("Tavily 检索深度须为 basic 或 advanced。")
        response = await self._request(
            "POST",
            "https://api.tavily.com/search",
            service=f"tavily.search.{depth}",
            headers={"Authorization": f"Bearer {self.settings.tavily_api_key}"},
            json={"query": query, "max_results": count, "search_depth": depth},
        )
        try:
            return [
                {
                    "title": str(v.get("title", "")),
                    "url": v["url"],
                    "text": str(v.get("content", ""))[:12000],
                    "provider": "tavily",
                }
                for v in response.json()["results"][:count]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError("Tavily 返回了无法解析的数据。") from exc
