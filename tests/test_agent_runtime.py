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


async def test_supervisor_replans_using_step_results_before_releasing_answer(request_data, monkeypatch):
    from research_agent.agent import prompts

    calls = []

    async def fake_role(
        request,
        role_prompt,
        content,
        max_turns,
        tools=None,
        allow_artifacts=False,
        deny=frozenset(),
    ):
        calls.append(role_prompt)
        if role_prompt == prompts.SKILL_ROUTER:
            return '{"mode":"research","skills":[],"diagram":false}'
        if role_prompt == prompts.PLANNER:
            if calls.count(prompts.PLANNER) == 1:
                return '{"steps":["查找论文 A", "阅读论文 A 的旧版"]}'
            if calls.count(prompts.PLANNER) == 2:
                assert "发现正式版本 B" in content
                assert "阅读论文 A 的旧版" in content
                return '{"steps":["核对正式版本 B"]}'
            assert "已核对 B 的实验设置" in content
            return '{"steps":[]}'
        if role_prompt == prompts.EXECUTOR:
            assert tools is not None
            if calls.count(prompts.EXECUTOR) == 1:
                assert content.endswith("查找论文 A")
                return "发现正式版本 B"
            assert content.endswith("核对正式版本 B")
            return "已核对 B 的实验设置"
        assert role_prompt == prompts.SUPERVISOR and tools is None
        assert "已核对 B 的实验设置" in content
        return "自主完成的研究答案"

    monkeypatch.setattr("research_agent.agent.runtime.call_role", fake_role)
    events = [event async for event in run_agent(request_data)]
    assert calls == [
        prompts.SKILL_ROUTER, prompts.PLANNER, prompts.EXECUTOR,
        prompts.PLANNER, prompts.EXECUTOR, prompts.PLANNER, prompts.SUPERVISOR,
    ]
    assert [event["text"] for event in events if event["type"] == "delta"] == ["自主完成的研究答案"]
    assert events[-1] == {"type": "done"}
    assert [event["stage"] for event in events if event["type"] == "status"] == [
        "routing",
        "supervising",
        "executing",
        "executing",
    ]


async def test_missing_key_is_explicit_error(request_data):
    request_data.settings.deepseek_api_key = ""
    events = [event async for event in run_agent(request_data)]
    assert events[-1]["type"] == "error"
    assert "DEEPSEEK_API_KEY" in events[-1]["message"]
    assert not any(event["type"] == "done" for event in events)


async def test_word_mcp_failure_keeps_research_reply(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    async def answer_role(request, role, content, *args, **kwargs):
        if role == prompts.SKILL_ROUTER:
            return '{"mode":"research","skills":[],"diagram":false}'
        return "这是一段已完成的研究回答。"

    async def unavailable(markdown):
        raise TimeoutError("internal diagnostic")

    request_data.prompt = "请精读这篇论文，导出成 Word 文档"
    monkeypatch.setattr(runtime, "call_role", answer_role)
    monkeypatch.setattr(runtime, "export_word", unavailable)
    events = [event async for event in run_agent(request_data)]
    text = "".join(event["text"] for event in events if event["type"] == "delta")
    assert "已完成的研究回答" in text
    assert "Word 附件导出失败" in text
    assert not any(event["type"] == "artifact" for event in events)
    assert events[-2]["status"] == "failed"
    assert events[-1] == {"type": "done"}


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
    assert "不可包含路径" in result["content"][0]["text"]
    result = await tools.invoke("create_file", {"name": "file.exe", "content": "data"})
    assert result["is_error"]
    assert "支持的后缀" in result["content"][0]["text"]
    result = await tools.invoke("create_file", {"name": "report.html", "content": "a" * 100_001})
    assert result["is_error"]
    assert "内容最多 100000 字符" in result["content"][0]["text"]
    svg = render_diagram("<script>alert(1)</script>", ["A & B", "Output"], [[0, 1]])
    assert "<script>" not in svg
    assert "&lt;script&gt;" in svg
    assert "A &amp; B" in svg
    with pytest.raises(ValueError):
        render_diagram("bad", ["only one"], [[0, 2]])
    artifact = await tools.dispatch("create_file", {"name": "model.py", "content": "print('hi')"})
    assert artifact["status"] == "created"
    assert not (request_data.workspace / "model.py").exists()


async def test_malformed_html_tool_arguments_are_recoverable(request_data):
    queue = asyncio.Queue()
    tools = RunTools(request_data, queue)
    create_file = next(tool for tool in tools.functions() if tool.name == "create_file")
    malformed = '{"name":"report.html","content":"private truncated markup'
    error = json.loads(await create_file.on_invoke_tool(None, malformed))
    assert error["is_error"]
    assert "JSON 不完整" in error["content"][0]["text"]
    trace = [queue.get_nowait() for _ in range(queue.qsize())]
    assert trace[0]["input"] == {"参数字符数": len(malformed)}
    assert trace[-1]["status"] == "failed"
    assert "private truncated markup" not in json.dumps(trace)
    assert not tools.artifacts

    invalid_shape = json.loads(await create_file.on_invoke_tool(None, "[]"))
    assert invalid_shape["is_error"]
    assert "Schema" in invalid_shape["content"][0]["text"]
    valid = json.dumps({"name": "report.html", "content": "<!DOCTYPE html><h1>报告</h1>"})
    recovered = json.loads(await create_file.on_invoke_tool(None, valid))
    assert not recovered["is_error"]
    assert tools.artifacts[0]["name"] == "report.html"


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
                assert "function_call_output" not in json.dumps(body["messages"])
                assert "call_1" not in json.dumps(body["messages"])
                assert "[]" in json.dumps(body["messages"])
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


async def test_supervisor_receives_full_tool_set_and_live_budget(request_data, monkeypatch):
    from types import SimpleNamespace

    from research_agent.agent import prompts

    captured = {}

    async def run(agent, **kwargs):
        captured["tools"] = {tool.name for tool in agent.tools}
        captured["instructions"] = agent.instructions
        return SimpleNamespace(final_output="answer")

    monkeypatch.setattr("research_agent.agent.runtime.Runner.run", run)
    tools = RunTools(request_data, asyncio.Queue())
    assert await _query_role(request_data, prompts.SUPERVISOR, "Task", 4, tools, True) == "answer"
    assert {"read_document", "search_web", "delegate_task", "create_diagram"} <= captured["tools"]
    context = SimpleNamespace(usage=SimpleNamespace(requests=3))
    tools.search_calls = 5
    instruction_text = captured["instructions"](context, None)
    assert "[本轮预算]" in instruction_text
    assert "剩余模型轮次：1" in instruction_text
    assert "剩余搜索次数：1" in instruction_text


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
    assert [(e["input"]["name"], e["input"].get("path")) for e in calls] == [
        ("drawio", None),
        ("scientific-critical-thinking", None),
        ("scientific-critical-thinking", "references/experimental_design.md"),
    ]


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

    async def role(request, prompt, content, *args, **kwargs):
        if prompt == prompts.SKILL_ROUTER:
            return '{"mode":"research","skills":[],"diagram":true}'
        assert prompt == prompts.SUPERVISOR
        return "研究答案；图生成失败，可以重试。"

    monkeypatch.setattr(runtime, "prepare_skills", prepare)
    monkeypatch.setattr(runtime, "ensure_diagram", diagram)
    monkeypatch.setattr(runtime, "call_role", role)
    queue = asyncio.Queue()
    await runtime._workflow(request_data, queue)
    events = []
    while not queue.empty():
        events.append(await queue.get())
    assert any(e.get("text", "").startswith("研究答案") for e in events)
    assert any(
        e.get("type") == "status" and "SVG 生成未通过校验" in e.get("message", "") for e in events
    )
    assert events[-1]["type"] == "done"


async def test_supervisor_failure_does_not_leak_provider_errors(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    async def role(request, prompt, *args):
        if prompt == prompts.SKILL_ROUTER:
            return '{"mode":"research","skills":[],"diagram":false}'
        raise TimeoutError("private provider error")

    monkeypatch.setattr(runtime, "call_role", role)
    events = [e async for e in runtime.run_agent(request_data)]
    assert events[-1]["type"] == "error"
    assert "private provider" not in json.dumps(events)


async def test_supervisor_checkpoint_is_delivered_on_failure(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    request_data.checkpoint = "已取得的部分研究结果"
    request_data.settings.deepseek_api_key = "test"

    async def role(request, prompt, *args):
        if prompt == prompts.SKILL_ROUTER:
            return '{"mode":"research","skills":[],"diagram":false}'
        raise runtime.AgentFailure("阶段失败")

    monkeypatch.setattr(runtime, "call_role", role)
    events = [e async for e in runtime.run_agent(request_data)]
    assert any(e["type"] == "delta" and "已取得的部分研究结果" in e["text"] for e in events)
    assert events[-1]["type"] == "done"


async def test_disabled_all_skills_still_routes_general(request_data):
    from research_agent.agent.preparation import prepare_skills

    async def route(*args):
        return '{"mode":"general","skills":[],"diagram":false}'

    tools = RunTools(request_data, asyncio.Queue())
    await prepare_skills(request_data, tools, "你好", route)
    assert request_data.general_task
    assert tools.calls == 0


async def test_search_limit_is_configurable(request_data, monkeypatch):
    request_data.settings.agent_search_call_limit = 2
    tools = RunTools(request_data, asyncio.Queue())

    async def search(query, count):
        return [{"title": "hit", "url": "https://e.org/p", "text": "t"}]

    monkeypatch.setattr(tools.provider, "search", search)
    await tools.invoke("search_web", {"query": "q1"})
    await tools.invoke("search_web", {"query": "q2"})
    result = await tools.invoke("search_web", {"query": "q3"})
    assert result["is_error"]
    assert "已完成2次搜索" in result["content"][0]["text"]


async def test_read_window_is_configurable(request_data):
    request_data.settings.read_window_chars = 100
    request_data.documents = [{"id": "mine", "name": "p.txt", "text": "内容" * 200}]
    tools = RunTools(request_data, asyncio.Queue())
    result = await tools.dispatch("read_document", {"document_id": "mine"})
    assert len(result["text"]) == 100
    assert result["has_more"] is True
    assert result["next_offset"] == 100
    result = await tools.dispatch("read_document", {"document_id": "mine", "offset": 25})
    assert result["offset"] == 100
    assert result["next_offset"] == 200


async def test_unproductive_document_reads_close_only_the_current_role(request_data):
    request_data.documents = [{"id": "mine", "name": "paper.txt", "text": "Results and discussion"}]
    tools = RunTools(request_data, asyncio.Queue())
    read = next(tool for tool in tools.functions() if tool.name == "read_document")
    for query in ("missing", "not here", "no match"):
        result = await read.on_invoke_tool(None, json.dumps({"document_id": "mine", "find": query}))
        assert '"found": false' in json.loads(result)["content"][0]["text"]
    assert not read.is_enabled(None, None)
    retry = await read.on_invoke_tool(None, '{"document_id":"mine"}')
    assert json.loads(retry)["is_error"]
    reviewer_read = next(tool for tool in tools.functions() if tool.name == "read_document")
    assert reviewer_read.is_enabled(None, None)
    result = await reviewer_read.on_invoke_tool(None, '{"document_id":"mine"}')
    assert "Results and discussion" in result
    assert not reviewer_read.is_enabled(None, None)


@pytest.mark.parametrize("read_full_documents", [False, True])
async def test_focused_reads_stop_after_six_new_windows_unless_full_read_requested(
    request_data, read_full_documents
):
    request_data.search_scope = "focused"
    request_data.read_full_documents = read_full_documents
    request_data.settings.read_window_chars = 1000
    request_data.documents = [{"id": "mine", "name": "paper.txt", "text": "a" * 8000}]
    tools = RunTools(request_data, asyncio.Queue())
    read = next(tool for tool in tools.functions() if tool.name == "read_document")
    for offset in range(0, 6000, 1000):
        result = await read.on_invoke_tool(
            None, json.dumps({"document_id": "mine", "offset": offset})
        )
        assert not json.loads(result)["is_error"]
    assert read.is_enabled(None, None) == read_full_documents


@pytest.mark.parametrize("finalizer_echoes_trace", [False, True])
async def test_internal_tool_transcript_is_not_delivered_as_an_answer(
    request_data, monkeypatch, finalizer_echoes_trace
):
    from types import SimpleNamespace

    from research_agent.agent import prompts

    request_data.checkpoint = "已取得的论文依据。"
    raw = json.dumps({
        "type": "function_call", "id": "fake_id", "call_id": "call_00_read16000",
        "arguments": '{"offset":16000}', "name": "read_document",
    })
    trace = raw + "\n\n" + raw
    calls = []

    async def run(agent, **kwargs):
        calls.append((agent, kwargs))
        if len(calls) == 1:
            return SimpleNamespace(final_output=trace, new_items=[
                SimpleNamespace(type="tool_call_item", output=raw),
                SimpleNamespace(
                    type="tool_call_output_item",
                    output=json.dumps(RunTools.result({"text": "已读论文正文。"}), ensure_ascii=False),
                ),
            ])
        return SimpleNamespace(final_output=trace if finalizer_echoes_trace else "结合论文的研究建议。")

    monkeypatch.setattr("research_agent.agent.runtime.Runner.run", run)
    output = await _query_role(
        request_data, prompts.SUPERVISOR, "附件及研究问题", 5,
        RunTools(request_data, asyncio.Queue()),
    )
    assert len(calls) == 2
    final_agent, final_args = calls[-1]
    assert not final_agent.tools
    assert "已读论文正文" in final_args["input"]
    assert "call_00_read16000" not in final_args["input"]
    assert "fake_id" not in output
    assert output == ("已取得的论文依据。" if finalizer_echoes_trace else "结合论文的研究建议。")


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


async def test_search_stalls_on_duplicate_papers_but_cached_verification_continues(
    request_data, monkeypatch
):
    tools = RunTools(request_data, asyncio.Queue())
    search_calls, fetch_calls = [], []
    urls = [
        "https://arxiv.org/abs/2512.00001v1",
        "https://arxiv.org/pdf/2512.00001v2.pdf?utm_source=search",
        "https://example.org/published",
    ]

    async def search(query, count):
        search_calls.append(query)
        return [{"url": urls[int(query)], "title": "A Study of Citation Networks"}]

    async def fetch(url):
        fetch_calls.append(url)
        return {"url": url, "text": "a" * 20000}

    monkeypatch.setattr(tools.provider, "search", search)
    monkeypatch.setattr(tools.provider, "fetch", fetch)
    for query in ("0", "1", "2"):
        assert not (await tools.invoke("search_web", {"query": query}))["is_error"]
    assert tools.new_works == 1
    assert (await tools.invoke("search_web", {"query": "3"}))["is_error"]
    assert not (await tools.invoke("fetch_page", {"url": urls[0]}))["is_error"]
    request_data.stop_research = True
    assert not (await tools.invoke("fetch_page", {"url": urls[0], "offset": 16000}))["is_error"]
    assert (await tools.invoke("fetch_page", {"url": urls[1]}))["is_error"]
    assert search_calls == ["0", "1", "2"]
    assert fetch_calls == [urls[0]]


async def test_broad_search_can_expand_and_then_stop_on_coverage(request_data, monkeypatch):
    request_data.settings.agent_search_call_limit = 8
    request_data.search_scope = "focused"
    tools = RunTools(request_data, asyncio.Queue())
    assert tools.search_limit == 3
    request_data.search_scope = "broad"
    assert tools.search_limit == 8

    async def search(query, count):
        return [{"url": f"https://example.org/papers/{query}"}]

    monkeypatch.setattr(tools.provider, "search", search)
    for index in range(7):
        assert not (await tools.invoke("search_web", {"query": str(index)}))["is_error"]
    await tools.invoke("finish_search", {"reason": "用户指定的三个子问题都有来源。"})
    assert (await tools.invoke("search_web", {"query": "8"}))["is_error"]
    assert tools.search_calls == 7
    tool = next(tool for tool in tools.functions() if tool.name == "search_web")
    assert not tool.is_enabled(None, None)


async def test_scratch_tools_isolate_files_and_keep_content_out_of_trace(request_data):
    tools = RunTools(request_data, asyncio.Queue())
    notes = request_data.workspace / "context-notes.jsonl"
    notes.write_text("persistent", encoding="utf-8")
    content = "Beta\nAlpha\nBeta"
    assert not (await tools.invoke("write_file", {"name": "papers.txt", "content": content}))[
        "is_error"
    ]
    result = await tools.invoke("bash", {"command": "uniq", "name": "papers.txt"})
    assert json.loads(result["content"][0]["text"])["text"] == "Beta\nAlpha"
    assert (await tools.invoke("write_file", {"name": "../context-notes.jsonl", "content": "no"}))[
        "is_error"
    ]
    assert (await tools.invoke("bash", {"command": "grep; python", "name": "papers.txt"}))[
        "is_error"
    ]
    assert notes.read_text(encoding="utf-8") == "persistent"
    while not tools.queue.empty():
        trace = json.dumps(tools.queue.get_nowait(), ensure_ascii=False)
        assert "Beta" not in trace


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


async def test_delegate_task_runs_specialist_with_scoped_tools(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    calls = []

    async def fake_call(
        request,
        role_prompt,
        content,
        max_turns,
        tools=None,
        allow_artifacts=False,
        deny=frozenset(),
    ):
        calls.append((role_prompt, max_turns, deny, tools is not None))
        return "调查结果：证据X"

    monkeypatch.setattr(runtime, "call_role", fake_call)
    tools = RunTools(request_data, asyncio.Queue())
    result = await tools.dispatch(
        "delegate_task", {"task_type": "investigate", "task": "检索ECG自监督方法"}
    )
    assert result["output"] == "调查结果：证据X"
    role_prompt, max_turns, deny, has_tools = calls[0]
    assert role_prompt == prompts.INVESTIGATOR
    assert max_turns == 10
    assert deny == {"delegate_task", "ask_user"}
    assert has_tools
    assert tools.delegations == 1
    error = await tools.invoke("delegate_task", {"task_type": "unknown", "task": "x"})
    assert error["is_error"]


async def test_deep_analysis_delegation_can_read_documents(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    calls = []

    async def fake_call(request, role_prompt, content, max_turns, tools=None, **kwargs):
        calls.append((role_prompt, max_turns, tools, kwargs.get("deny", frozenset())))
        return "研读结果：方法要点"

    monkeypatch.setattr(runtime, "call_role", fake_call)
    tools = RunTools(request_data, asyncio.Queue())
    result = await tools.dispatch(
        "delegate_task", {"task_type": "deep_analysis", "task": "研读附件论文的方法章节"}
    )
    assert "研读结果" in result["output"]
    role_prompt, max_turns, passed_tools, deny = calls[0]
    assert role_prompt == prompts.DEEP_ANALYSIS
    assert max_turns == 12
    assert passed_tools is not tools and passed_tools.sources is tools.sources
    assert deny == {"delegate_task", "ask_user"}


async def test_review_delegation_may_read_documents_but_not_search(request_data, monkeypatch):
    from research_agent.agent import runtime

    calls = []

    async def fake_call(request, role_prompt, content, max_turns, tools=None, **kwargs):
        calls.append((role_prompt, tools, kwargs.get("deny", frozenset())))
        return "复核结果"

    monkeypatch.setattr(runtime, "call_role", fake_call)
    tools = RunTools(request_data, asyncio.Queue())
    await tools.dispatch("delegate_task", {"task_type": "review", "task": "核对草稿数字"})
    _, passed_tools, deny = calls[0]
    assert passed_tools is not tools and passed_tools.sources is tools.sources
    assert "search_web" in deny and "read_document" not in deny and "delegate_task" in deny


async def test_search_quota_is_fresh_per_delegation_even_for_the_same_specialist(
    request_data, monkeypatch,
):
    from research_agent.agent import prompts, runtime

    request_data.settings.agent_search_call_limit = 1
    request_data.settings.agent_search_reserve = 0
    supervisor = RunTools(request_data, asyncio.Queue())
    queries = []
    scopes = []

    async def search(query, count):
        queries.append(query)
        return [{"url": f"https://example.org/{query}", "title": query}]

    async def investigate(request, role_prompt, content, max_turns, tools, **kwargs):
        assert role_prompt == prompts.INVESTIGATOR
        assert tools.search_calls == 0 and not tools.search_closed
        scopes.append(tools)
        cached = await tools.invoke("search_web", {"query": "shared"})
        assert not cached["is_error"] and tools.search_calls == 0
        result = await tools.invoke("search_web", {"query": f"topic{len(scopes)}"})
        assert not result["is_error"] and tools.search_calls == 1
        blocked = await tools.invoke("search_web", {"query": "over-limit"})
        assert blocked["is_error"]
        return "证据"

    monkeypatch.setattr(supervisor.provider, "search", search)
    monkeypatch.setattr(runtime, "call_role", investigate)
    assert not (await supervisor.invoke("search_web", {"query": "shared"}))["is_error"]
    for topic in ("A", "B"):
        result = await supervisor.invoke(
            "delegate_task", {"task_type": "investigate", "task": topic},
        )
        assert not result["is_error"]
    assert scopes[0] is not scopes[1]
    assert supervisor.search_calls == 1 and supervisor.search_closed
    assert queries == ["shared", "topic1", "topic2"]
    assert len(supervisor.sources) == 3


async def test_delegation_failure_reports_specialist_and_exception_type(request_data, monkeypatch):
    from research_agent.agent import runtime

    async def failing_call(*args, **kwargs):
        raise RuntimeError("internal detail that must not leak")

    monkeypatch.setattr(runtime, "call_role", failing_call)
    tools = RunTools(request_data, asyncio.Queue())
    result = await tools.invoke("delegate_task", {"task_type": "investigate", "task": "检索"})
    assert result["is_error"]
    text = json.loads(result["content"][0]["text"])["error"]
    assert "文献检索" in text and "RuntimeError" in text
    assert "internal detail" not in text


async def test_arxiv_empty_results_return_english_syntax_hint(request_data, monkeypatch):
    tools = RunTools(request_data, asyncio.Queue())

    async def arxiv(query, count):
        return []

    monkeypatch.setattr(tools.provider, "arxiv", arxiv)
    result = await tools.dispatch("search_arxiv", {"query": "扩散模型分子生成"})
    assert result["results"] == []
    assert "英文关键词" in result["notice"]


async def test_search_nudges_agent_toward_attached_documents(request_data, monkeypatch):
    request_data.documents = [{"id": "mine", "name": "paper.pdf", "text": "[第 1 页]\n正文"}]
    tools = RunTools(request_data, asyncio.Queue())

    async def search(query, count):
        return [{"title": "hit", "url": "https://e.org/p", "text": "t"}]

    monkeypatch.setattr(tools.provider, "search", search)
    first = await tools.dispatch("search_web", {"query": "ECG"})
    assert "notice" in first
    assert first["results"][0]["title"] == "hit"
    tools.document_reads = 1  # simulate that the agent read the attachment first
    second = await tools.dispatch("search_web", {"query": "ECG followup"})
    assert "notice" not in second


async def test_create_diagram_always_delivers_svg_artifact(request_data):
    tools = RunTools(request_data, asyncio.Queue())
    result = await tools.dispatch(
        "create_diagram",
        {
            "title": "Model",
            "name": "model.svg",
            "nodes": [{"id": "a", "label": "A", "stage": 0, "lane": 0}],
            "edges": [],
        },
    )
    assert result["svg"]["status"] == "created"
    assert tools.artifacts[0]["media_type"] == "image/svg+xml"
    assert "<svg" in tools.artifacts[0]["content"]
    assert "drawio" not in result  # draw.io not configured in test settings


async def test_configured_drawio_keeps_editable_file_when_mcp_entry_missing(request_data, tmp_path):
    from xml.etree import ElementTree

    request_data.settings.drawio_mcp_entry = str(tmp_path / "missing.js")
    tools = RunTools(request_data, asyncio.Queue())
    result = await tools.dispatch(
        "create_diagram",
        {"title": "Model", "nodes": [{"id": "a", "label": "A", "stage": 0, "lane": 0}], "edges": []},
    )
    assert "DRAWIO_MCP_ENTRY" in result["drawio_note"]
    assert result["drawio"]["name"].endswith(".drawio")
    graph = ElementTree.fromstring(tools.artifacts[-1]["content"])
    assert graph.tag == "mxGraphModel" and graph.get("data-preview-url") is None


async def test_context_notes_persist_dedupe_and_load_relevantly(request_data, tmp_path):
    from research_agent.agent.context_store import append_notes, load_relevant_notes

    request_data.workspace = tmp_path
    assert await load_relevant_notes(request_data, 4000) == ([], "")
    assert (
        append_notes(
            request_data.workspace,
            [
                {
                    "type": "conclusion",
                    "content": "ECG论文的AUROC为85.78，见第8页Table 5",
                    "evidence": "85.78",
                },
                {"type": "fact", "content": "周末天气话题", "evidence": "天气"},
            ],
        )
        == 2
    )
    request_data.prompt = "该论文的AUROC是多少"
    selected, _ = await load_relevant_notes(request_data, 4000)
    assert len(selected) == 1
    assert "AUROC" in selected[0]["content"]
    assert (
        append_notes(
            request_data.workspace,
            [{"type": "fact", "content": "ECG论文的AUROC为85.78，见第8页Table 5", "evidence": "x"}],
        )
        == 0
    )


async def test_remember_context_after_reply_persists_validated_notes(
    request_data, monkeypatch, tmp_path
):
    import json as jsonlib

    from research_agent.agent import prompts, runtime

    request_data.workspace = tmp_path

    async def fake_role(request, role_prompt, content, max_turns, *args, **kwargs):
        assert role_prompt == prompts.CONTEXT_NOTE
        return jsonlib.dumps(
            {
                "items": [
                    {
                        "type": "conclusion",
                        "content": "模型在三尺度消融平均AUROC 85.78",
                        "evidence": "平均AUROC 85.78",
                    },
                    {"type": "fact", "content": "伪造：不在回答中", "evidence": "不存在的内容"},
                ]
            }
        )

    monkeypatch.setattr(runtime, "call_role", fake_role)
    count = await runtime.remember_context_after_reply(
        request_data, "最终回答：平均AUROC 85.78（第8页）"
    )
    assert count == 1
    persisted = (tmp_path / "context-notes.jsonl").read_text(encoding="utf-8")
    assert "85.78" in persisted
    assert "伪造" not in persisted


async def test_search_reserve_requires_a_gap_and_stops_without_progress(request_data, monkeypatch):
    request_data.settings.agent_search_call_limit = 1
    request_data.settings.agent_search_reserve = 3
    tools = RunTools(request_data, asyncio.Queue())
    calls = []

    async def search(query, count):
        calls.append(query)
        url = "https://example.org/" + ("first" if query == "first" else "second")
        return [{"title": query, "url": url, "text": "paper"}]

    async def fetch(url):
        return {"title": "Publisher", "url": url, "text": "verified from original"}

    monkeypatch.setattr(tools.provider, "search", search)
    monkeypatch.setattr(tools.provider, "fetch", fetch)
    first = await tools.invoke("search_web", {"query": "first"})
    assert first == await tools.invoke("search_web", {"query": "first", "count": 5})
    assert (await tools.invoke("search_web", {"query": "second"}))["is_error"]
    assert not (await tools.invoke("search_web", {"query": "second", "evidence_gap": "venue"}))[
        "is_error"
    ]
    assert (await tools.invoke("search_web", {"query": "third", "evidence_gap": "venue"}))[
        "is_error"
    ]
    assert not (await tools.invoke("search_web", {"query": "third", "evidence_gap": "dataset"}))[
        "is_error"
    ]
    assert (await tools.invoke("search_web", {"query": "fourth", "evidence_gap": "year"}))[
        "is_error"
    ]
    assert not (await tools.invoke("fetch_page", {"url": "https://example.org/second"}))["is_error"]
    assert calls == ["first", "second", "third"]
