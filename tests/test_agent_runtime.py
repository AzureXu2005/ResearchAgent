import asyncio
import json

import pytest

from research_agent.agent import AgentRequest, run_agent
from research_agent.agent.runtime import _query_role, call_role, context_for
from research_agent.agent.tools import RunTools, render_diagram
from research_agent.config import Settings


@pytest.fixture
def request_data(tmp_path):
    async def knowledge(query):
        return []

    return AgentRequest(
        user_id="user-a",
        conversation_id="conversation-a",
        prompt="请分析ECG论文",
        history=[],
        summary="",
        memories=[],
        skills=[],
        documents=[],
        workspace=tmp_path,
        settings=Settings(_env_file=None, deepseek_api_key="fake-key"),
        knowledge_search=knowledge,
    )


async def test_all_four_agents_execute_and_only_reviewed_answer_is_released(
    request_data, monkeypatch
):
    calls = []

    async def fake_role(
        request, role_prompt, content, max_turns, tools=None, allow_artifacts=False
    ):
        calls.append(role_prompt)
        return [
            '{"mode":"research","skills":[],"diagram":false}',
            "plan",
            "evidence",
            "draft",
            "verified answer",
        ][len(calls) - 1]

    monkeypatch.setattr("research_agent.agent.runtime.call_role", fake_role)
    events = [event async for event in run_agent(request_data)]
    assert len(calls) == 5
    assert [event["text"] for event in events if event["type"] == "delta"] == ["verified answer"]
    assert events[-1] == {"type": "done"}
    assert [event["stage"] for event in events if event["type"] == "status"] == [
        "routing",
        "planning",
        "research",
        "analysis",
        "review",
    ]


async def test_missing_key_is_explicit_error(request_data):
    request_data.settings.deepseek_api_key = ""
    events = [event async for event in run_agent(request_data)]
    assert events[-1]["type"] == "error"
    assert "DEEPSEEK_API_KEY" in events[-1]["message"]
    assert not any(event["type"] == "done" for event in events)


async def test_sdk_failure_does_not_leak_exception_or_release_draft(request_data, monkeypatch):
    async def fake_role(*args, **kwargs):
        raise RuntimeError("fake-key private traceback")

    monkeypatch.setattr("research_agent.agent.runtime.call_role", fake_role)
    events = [event async for event in run_agent(request_data)]
    assert events[-1]["type"] == "error"
    assert "fake-key" not in json.dumps(events)


async def test_compaction_preserves_recent_history_and_counts_old_messages(
    request_data, monkeypatch
):
    request_data.settings.context_budget_chars = 12000
    request_data.history = [
        {"role": "user", "content": f"turn-{n} " + "x" * 2000} for n in range(8)
    ]
    request_data.history[-1]["content"] = "recent exact constraint"

    async def fake_role(*args, **kwargs):
        return "preserved goal; source https://arxiv.org/abs/123; unresolved issue"

    monkeypatch.setattr("research_agent.agent.runtime.call_role", fake_role)
    queue = asyncio.Queue()
    context = await context_for(request_data, queue)
    events = []
    while not queue.empty():
        events.append(await queue.get())
    compacted = next(e for e in events if e["type"] == "context")
    assert compacted["compressed_messages"] > 0
    assert "recent exact constraint" in context
    assert "https://arxiv.org/abs/123" in context
    assert len(request_data.history) == 8


async def test_tools_enforce_current_turn_document_and_skill_scope(request_data):
    request_data.documents = [{"id": "mine", "name": "paper.pdf", "text": "[Page 1] evidence"}]
    request_data.skills = [{"name": "mine", "content": "summarize"}]
    tools = RunTools(request_data, asyncio.Queue())
    assert (await tools.invoke("read_document", {"document_id": "other-user"}))["is_error"]
    assert (await tools.invoke("read_skill", {"name": "other-user"}))["is_error"]
    result = await tools.dispatch("read_document", {"document_id": "mine"})
    assert "[Page 1]" in result["text"]


async def test_artifacts_are_text_only_and_svg_escapes_injection(request_data):
    queue = asyncio.Queue()
    tools = RunTools(request_data, queue)
    result = await tools.invoke("create_file", {"name": "../secret.py", "content": "pass"})
    assert result["is_error"]
    result = await tools.invoke("create_file", {"name": "attack.html", "content": "<script/>"})
    assert result["is_error"]
    svg = render_diagram("<script>alert(1)</script>", ["A & B", "Output"], [[0, 1]])
    assert "<script>" not in svg
    assert "&lt;script&gt;" in svg
    assert "A &amp; B" in svg
    with pytest.raises(ValueError):
        render_diagram("bad", ["only one"], [[0, 2]])
    artifact = await tools.dispatch("create_file", {"name": "model.py", "content": "print('hi')"})
    assert artifact["status"] == "created"
    assert not (request_data.workspace / "model.py").exists()


async def test_generator_close_cancels_model_work(request_data, monkeypatch):
    cancelled = asyncio.Event()

    async def fake_role(*args, **kwargs):
        try:
            await asyncio.sleep(100)
        finally:
            cancelled.set()

    monkeypatch.setattr("research_agent.agent.runtime.call_role", fake_role)
    stream = run_agent(request_data)
    assert (await anext(stream))["stage"] == "routing"
    await stream.aclose()
    assert cancelled.is_set()


async def test_single_oversized_history_is_compressed_instead_of_silently_truncated(
    request_data, monkeypatch
):
    request_data.settings.context_budget_chars = 12000
    request_data.history = [{"role": "user", "content": "critical original " + "x" * 40000}]
    seen = []

    async def fake_role(request, role_prompt, content, *args, **kwargs):
        seen.append(content)
        return "critical original; bibliography; unresolved issue"

    monkeypatch.setattr("research_agent.agent.runtime.call_role", fake_role)
    queue = asyncio.Queue()
    context = await context_for(request_data, queue)
    events = []
    while not queue.empty():
        events.append(await queue.get())
    assert len(context) < 12000
    assert len(seen) > 1
    assert sum(e.get("compressed_messages", 0) for e in events) == 1
    assert len(request_data.history[0]["content"]) > 40000


async def test_role_handoff_is_budgeted_with_original_question_preserved(request_data, monkeypatch):
    request_data.settings.context_budget_chars = 12000
    seen = []

    async def fake_query(request, role_prompt, content, *args, **kwargs):
        seen.append(content)
        return "summary with https://arxiv.org/abs/123 and retained constraints"

    monkeypatch.setattr("research_agent.agent.runtime._query_role", fake_query)
    await call_role(request_data, "review role", "evidence " * 10000, 3)
    assert len(seen) == 2
    assert all(len(content) <= 12000 for content in seen)
    assert request_data.prompt in seen[-1]
    assert "https://arxiv.org/abs/123" in seen[-1]


@pytest.mark.parametrize("max_turns", [1, 3])
async def test_real_openai_runner_uses_deepseek_chat_and_executes_function(
    request_data, monkeypatch, max_turns
):
    import httpx
    from openai import AsyncOpenAI

    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.host == "api.deepseek.com"
        assert request.url.path == "/chat/completions"
        assert request.headers["authorization"] == "Bearer fake-key"
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "list_documents", "arguments": "{}"},
                    }
                ],
            }
            finish = "tool_calls"
        else:
            if max_turns == 1:
                assert not body.get("tools")
                assert "function_call_output" in json.dumps(body["messages"])
                assert "list_documents" in json.dumps(body["messages"])
                assert "List" in json.dumps(body["messages"])
            else:
                assert any(m["role"] == "tool" for m in body["messages"])
            message, finish = {"role": "assistant", "content": "已读取附件目录。"}, "stop"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    def client_factory(**kwargs):
        kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return AsyncOpenAI(**kwargs)

    monkeypatch.setattr("research_agent.agent.runtime.AsyncOpenAI", client_factory)
    queue = asyncio.Queue()
    tools = RunTools(request_data, queue)
    output = await _query_role(request_data, "Read documents", "List", max_turns, tools)
    assert output == "已读取附件目录。"
    assert len(requests) == 2
    assert requests[0]["thinking"] == {"type": "disabled"}
    assert all(t["type"] == "function" for t in requests[0]["tools"])
    assert not any(
        t["function"]["name"] in {"shell", "bash", "computer"} for t in requests[0]["tools"]
    )
    events = []
    while not queue.empty():
        events.append(await queue.get())
    assert any(e["type"] == "step_start" and e["name"] == "list_documents" for e in events)
    assert any(e["type"] == "step_end" and e["output"] == [] for e in events)


async def test_planner_cannot_consume_research_tools(request_data, monkeypatch):
    from types import SimpleNamespace

    from research_agent.agent import prompts

    async def run(agent, **kwargs):
        names = {tool.name for tool in agent.tools}
        assert names == {"ask_user", "list_documents", "read_skill"}
        return SimpleNamespace(final_output="scope and plan")

    monkeypatch.setattr("research_agent.agent.runtime.Runner.run", run)
    tools = RunTools(request_data, asyncio.Queue())
    assert await _query_role(request_data, prompts.PLANNER, "Plan", 4, tools) == "scope and plan"


async def test_relevance_assessment_requires_real_source_and_hard_constraints(request_data):
    tools = RunTools(request_data, asyncio.Queue())
    args = {
        "source_id": "unknown",
        "relevance": "direct",
        "reason": "Same keyword",
        "matched_criteria": ["ECG"],
        "unmet_criteria": [],
    }
    assert (await tools.invoke("assess_source", args))["is_error"]
    tools.remember([{"title": "ECG study", "url": "https://example.com/paper", "text": "Evidence"}])
    args["source_id"] = "S1"
    args["unmet_criteria"] = ["Not self-supervised"]
    assert (await tools.invoke("assess_source", args))["is_error"]
    args["relevance"] = "excluded"
    result = await tools.invoke("assess_source", args)
    assert not result["is_error"]
    assert '"relevance": "excluded"' in tools.ledger()


async def test_skill_routing_loads_only_selected_resources(request_data):
    from research_agent.agent.preparation import prepare_skills
    from research_agent.skills import builtin_skills

    request_data.skills = builtin_skills()
    queue = asyncio.Queue()
    tools = RunTools(request_data, queue)

    async def route(*args):
        return json.dumps(
            {
                "skills": [
                    {
                        "name": "scientific-critical-thinking",
                        "paths": ["references/experimental_design.md", "../not-allowed"],
                    }
                ],
                "diagram": True,
            }
        )

    context, needs = await prepare_skills(request_data, tools, "user task", route)
    assert needs and "experimental_design.md" in context
    assert "检索与筛选" not in context
    events = []
    while not queue.empty():
        events.append(await queue.get())
    calls = [e for e in events if e["type"] == "step_start"]
    assert len(calls) == 2
    assert calls[1]["input"]["path"] == "references/experimental_design.md"


async def test_requested_diagram_is_materialized_and_invalid_spec_repaired(request_data):
    from research_agent.agent.preparation import ensure_diagram

    tools = RunTools(request_data, asyncio.Queue())
    calls = []

    async def design(*args):
        calls.append(1)
        if len(calls) == 1:
            return '{"not": "valid"}'
        return json.dumps(
            {
                "title": "Example",
                "nodes": [{"id": "input", "label": "Input", "stage": 0, "lane": 0}],
                "edges": [],
            }
        )

    await ensure_diagram(request_data, tools, "Evidence", design)
    assert len(calls) == 2
    assert tools.artifacts[0]["media_type"] == "image/svg+xml"
    assert "<svg" in tools.artifacts[0]["content"]


async def test_diagram_failure_keeps_research_reply(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    request_data.settings.deepseek_api_key = "test"

    async def prepare(*args):
        return "task context", True

    async def diagram(*args):
        raise runtime.AgentFailure("Invalid diagram")

    async def role(request, prompt, content, *args):
        if prompt == prompts.REVIEWER:
            assert "SVG 生成未通过校验" in content
            return "研究答案；图生成失败，可以重试。"
        return "Evidence and draft"

    monkeypatch.setattr(runtime, "prepare_skills", prepare)
    monkeypatch.setattr(runtime, "ensure_diagram", diagram)
    monkeypatch.setattr(runtime, "call_role", role)
    queue = asyncio.Queue()
    await runtime._workflow(request_data, queue)
    events = []
    while not queue.empty():
        events.append(await queue.get())
    assert any(e.get("text", "").startswith("研究答案") for e in events)
    assert events[-1]["type"] == "done"


async def test_reviewer_failure_delivers_saved_draft(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    async def role(request, prompt, *args):
        if prompt == prompts.SKILL_ROUTER:
            return '{"mode":"research","skills":[]}'
        if prompt == prompts.REVIEWER:
            raise TimeoutError("private provider error")
        if prompt == prompts.SYNTHESIZER:
            return "已根据第3页解释输入和输出。"
        return "原文证据，第3页。"

    monkeypatch.setattr(runtime, "call_role", role)
    events = [e async for e in runtime.run_agent(request_data)]
    assert events[-1] == {"type": "done"}
    assert "已根据第3页" in next(e["text"] for e in events if e["type"] == "delta")
    assert "private provider" not in json.dumps(events)


async def test_disabled_all_skills_still_routes_general(request_data):
    from research_agent.agent.preparation import prepare_skills

    async def route(*args):
        return '{"mode":"general","skills":[],"diagram":false}'

    tools = RunTools(request_data, asyncio.Queue())
    await prepare_skills(request_data, tools, "你好", route)
    assert request_data.general_task
    assert tools.calls == 0


async def test_search_count_cache_and_soft_stop(request_data, monkeypatch):
    tools = RunTools(request_data, asyncio.Queue())
    calls = []

    async def search(query, count):
        calls.append((query, count))
        return [{"title": "Evidence", "url": "https://example.org/paper", "text": "method"}]

    monkeypatch.setattr(tools.provider, "search", search)
    await tools.invoke("search_web", {"query": "ECG", "count": 3})
    await tools.invoke("search_web", {"query": "ECG", "count": 3})
    request_data.stop_research = True
    result = await tools.invoke("search_web", {"query": "new", "count": 3})
    assert result["is_error"]
    assert calls == [("ECG", 3)]
    assert "Evidence" in request_data.checkpoint


async def test_time_budget_requests_finalization_without_cancelling(request_data):
    from research_agent.jobs import JobManager

    request_data.settings.agent_timeout_seconds = 0
    request_data.event_queue = asyncio.Queue()
    worker = asyncio.current_task()
    await JobManager._watch_active(request_data, worker)
    assert request_data.stop_research
    assert not worker.cancelling()
    assert (await request_data.event_queue.get())["stage"] == "finalizing"


def test_every_tool_parameter_has_description_and_search_count(request_data):
    tools = RunTools(request_data, asyncio.Queue())

    def check(schema):
        for value in schema.get("properties", {}).values():
            assert value.get("description")
            check(value)
        if "items" in schema:
            check(schema["items"])

    for name, _, schema in tools.definitions():
        check(schema)
        if name in {"search_web", "search_arxiv"}:
            assert schema["properties"]["count"]["default"] == 5
