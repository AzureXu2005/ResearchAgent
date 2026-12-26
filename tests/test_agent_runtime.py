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


async def test_step_handoff_replans_without_extra_model_request(request_data, monkeypatch):
    from research_agent.agent import prompts

    roles = []

    async def fake_role(request, role, content, *args, **kwargs):
        roles.append(role)
        if role == prompts.SKILL_ROUTER:
            return '{"mode":"research","skills":[]}'
        if role == prompts.PLANNER:
            return '{"steps":["核对 A", "尝试旧版"]}'
        if role == prompts.EXECUTOR and content.endswith("核对 A"):
            return '{"result":"确认新版 B","remaining_steps":["核对新版 B"]}'
        if role == prompts.EXECUTOR:
            assert content.endswith("核对新版 B")
            return '{"result":"验证了 B","remaining_steps":[]}'
        assert role == prompts.SUPERVISOR and "验证了 B" in content
        return "最终回答"

    monkeypatch.setattr("research_agent.agent.runtime.call_role", fake_role)
    events = [event async for event in run_agent(request_data)]
    assert roles == [
        prompts.SKILL_ROUTER, prompts.PLANNER, prompts.EXECUTOR, prompts.EXECUTOR, prompts.SUPERVISOR,
    ]
    assert any(event.get("stage") == "replanning" for event in events)
    assert [event["text"] for event in events if event["type"] == "delta"] == ["最终回答"]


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
    from research_agent.agent.task_state import TaskState

    request_data.settings.context_budget_chars = 12000
    request_data.task = TaskState(
        goal="旧任务需要引用公开数据", constraints=["仅使用公开数据"],
    )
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
    assert "仅使用公开数据" in seen[-1]


@pytest.mark.parametrize("max_turns", [1, 3])
async def test_real_openai_runner_uses_deepseek_chat_and_executes_function(
    request_data, monkeypatch, max_turns
):
    import httpx
    from openai import AsyncOpenAI

    from research_agent.api_usage import collect_api_usage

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
                assert body["messages"][:2] == requests[0]["messages"][:2]
                tool_message = next(m for m in body["messages"] if m["role"] == "tool")
                assert json.loads(tool_message["content"])["budget"]["model_turns_left"] == 2
            message, finish = {"role": "assistant", "content": "已读取附件目录。"}, "stop"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                    "prompt_cache_hit_tokens": 4, "prompt_cache_miss_tokens": 6,
                },
            },
        )

    def client_factory(**kwargs):
        kwargs["http_client"] = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), event_hooks=kwargs["http_client"].event_hooks,
        )
        return AsyncOpenAI(**kwargs)

    monkeypatch.setattr("research_agent.agent.runtime.AsyncOpenAI", client_factory)
    queue = asyncio.Queue()
    tools = RunTools(request_data, queue)
    with collect_api_usage() as counts:
        output = await _query_role(request_data, "Read documents", "List", max_turns, tools)
    assert counts["deepseek.chat:deepseek-flash:研究助手"] == {
        "attempts": 2, "responses": 2, "successes": 2,
        "responses_with_usage": 2, "responses_with_cache_usage": 2,
        "input_tokens": 20, "output_tokens": 10, "cached_input_tokens": 8,
        "uncached_input_tokens": 12,
    }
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
        captured["input"] = kwargs["input"]
        captured["search"] = next(tool for tool in agent.tools if tool.name == "search_web")
        return SimpleNamespace(final_output="answer")

    monkeypatch.setattr("research_agent.agent.runtime.Runner.run", run)
    tools = RunTools(request_data, asyncio.Queue())
    assert await _query_role(request_data, prompts.SUPERVISOR, "Task", 4, tools, True) == "answer"
    assert {"read_document", "search_web", "delegate_task", "create_diagram"} <= captured["tools"]
    context = SimpleNamespace(usage=SimpleNamespace(requests=3))
    tools.search_calls = 5
    assert "[初始预算]" in captured["input"]
    assert "model_turns_left" not in captured["instructions"]
    result = json.loads(await captured["search"].on_invoke_tool(context, '{}'))
    assert result["budget"]["model_turns_left"] == 1
    assert result["budget"]["searches_left"] == 1


async def test_runtime_default_budget_preserves_multiple_full_paper_windows(request_data):
    import httpx
    from openai import AsyncOpenAI

    from research_agent.agent.runtime_context import RuntimeContextModel

    tools = RunTools(request_data, asyncio.Queue())
    items = [{"role": "user", "content": request_data.prompt}]
    for index in range(8):
        call_id = f"read-{index}"
        items.extend([
            {
                "type": "function_call", "call_id": call_id, "name": "read_document",
                "arguments": json.dumps({"document_id": "paper", "offset": index * 18000}),
            },
            {
                "type": "function_call_output", "call_id": call_id,
                "output": json.dumps({
                    "content": [{"type": "text", "text": "paper evidence " * 1200}],
                    "is_error": False,
                }),
            },
        ])
    async with AsyncOpenAI(
        api_key="fake-key", http_client=httpx.AsyncClient(trust_env=False),
    ) as client:
        model = RuntimeContextModel(
            request=request_data, run_tools=tools, model="deepseek-flash", openai_client=client,
        )
        selected, before, after = model._compact(items, "instructions and tools " * 500)
    assert before[0] > request_data.settings.context_budget_chars
    assert before[0] < request_data.settings.runtime_context_budget_chars
    assert before[1] < request_data.settings.runtime_context_budget_tokens
    assert before == after
    assert selected == items
    assert not tools.archived_results


@pytest.mark.parametrize("provider_overflow", [False, True])
async def test_runtime_context_compacts_tool_results_without_replaying_calls(
    request_data, monkeypatch, provider_overflow
):
    import httpx
    from openai import AsyncOpenAI

    from research_agent.agent import prompts, runtime

    request_data.settings.runtime_context_budget_chars = 200000 if provider_overflow else 28000
    request_data.settings.runtime_context_budget_tokens = 100000 if provider_overflow else 24000
    request_data.documents = [
        {"id": f"paper-{n}", "name": f"paper-{n}.pdf", "text": f"论文{n}的证据\n" + "测量指标 " * 2300}
        for n in range(3)
    ]
    tools = RunTools(request_data, asyncio.Queue())
    requests = []
    compacted_result = None
    rejected = False
    reads = 0

    def handler(request):
        nonlocal compacted_result, rejected, reads
        body = json.loads(request.content)
        requests.append(body)
        messages = body["messages"]
        assert request_data.prompt in json.dumps(messages, ensure_ascii=False)
        call_ids = [
            call["id"] for message in messages for call in message.get("tool_calls", [])
        ]
        assert [message["tool_call_id"] for message in messages if message["role"] == "tool"] == call_ids

        records = []
        for message in messages:
            if message["role"] != "tool":
                continue
            result = json.loads(message["content"])
            payload = json.loads(result["content"][0]["text"])
            if payload.get("runtime_compacted"):
                records.append(payload)
        if provider_overflow and reads == 3 and not rejected:
            assert not records
            rejected = True
            return httpx.Response(400, json={"error": {
                "message": "Maximum context length exceeded",
                "type": "invalid_request_error", "code": "context_length_exceeded",
            }})

        message, finish = {"role": "assistant", "content": None}, "tool_calls"
        if reads < 3:
            arguments = {"document_id": f"paper-{reads}"}
            name, call_id = "read_document", f"read-{reads}"
            reads += 1
        elif compacted_result is None:
            assert records, "a long ReAct history should be compacted"
            compacted_result = records[0]
            assert compacted_result["references"][0]["source_id"] == "S1"
            assert compacted_result["references"][0]["document_id"] == "paper-0"
            assert "论文0的证据" in compacted_result["preview"]
            name, call_id = "read_tool_result", "cached-result"
            arguments = {"result_id": compacted_result["result_id"], "offset": 0}
        else:
            last_result = json.loads(messages[-1]["content"])
            payload = json.loads(last_result["content"][0]["text"])
            assert "论文0的证据" in payload["text"]
            assert payload["next_offset"] is not None
            message, finish = {"role": "assistant", "content": "基于已取得的三篇论文证据完成分析。"}, "stop"
        if finish == "tool_calls":
            message["tool_calls"] = [{
                "id": call_id, "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }]
        return httpx.Response(200, json={
            "id": "chat-context", "object": "chat.completion", "created": 1,
            "model": "deepseek-flash",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    def client_factory(**kwargs):
        kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return AsyncOpenAI(**kwargs)

    monkeypatch.setattr(runtime, "AsyncOpenAI", client_factory)
    assert await _query_role(
        request_data, prompts.DEEP_ANALYSIS, "精读三篇论文", 8, tools,
    ) == "基于已取得的三篇论文证据完成分析。"
    assert tools.document_reads == 3
    assert tools.calls == 4
    assert len(requests) == (6 if provider_overflow else 5)
    assert len(tools.sources) == 3
    assert "论文0的证据" in tools.archived_results[compacted_result["result_id"]]
    assert len(tools.sources["paper-0:offset:0"]["text"]) > 10000
    child = RunTools(request_data, asyncio.Queue(), parent=tools)
    assert (await child.invoke("read_tool_result", {"result_id": compacted_result["result_id"]}))["is_error"]
    events = []
    while not tools.queue.empty():
        events.append(await tools.queue.get())
    code = "runtime_context_retry" if provider_overflow else "runtime_context_compacted"
    compression = next(event for event in events if event.get("code") == code)
    assert compression["input_characters_after"] < compression["input_characters_before"]


async def test_runtime_context_retry_exhaustion_finalizes_from_sources(request_data, monkeypatch):
    import httpx
    from openai import AsyncOpenAI

    from research_agent.agent import prompts, runtime

    request_data.settings.runtime_context_budget_chars = 200000
    request_data.documents = [
        {"id": "paper", "name": "paper.pdf", "text": "关键结论：模型指标为 0.91。\n" + "实验 " * 4000}
    ]
    tools = RunTools(request_data, asyncio.Queue())
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "read-1", "type": "function",
                "function": {"name": "read_document", "arguments": '{"document_id":"paper"}'},
            }]}
            finish = "tool_calls"
        elif len(requests) in (2, 3):
            return httpx.Response(400, json={"error": {
                "message": "context length exceeded",
                "code": "context_length_exceeded",
            }})
        else:
            assert len(requests) == 4
            assert not body.get("tools")
            assert "模型指标为 0.91" in json.dumps(body["messages"], ensure_ascii=False)
            message, finish = {"role": "assistant", "content": "已有证据显示指标为 0.91。"}, "stop"
        return httpx.Response(200, json={
            "id": "chat-overflow", "object": "chat.completion", "created": 1,
            "model": "deepseek-flash",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    def client_factory(**kwargs):
        kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return AsyncOpenAI(**kwargs)

    monkeypatch.setattr(runtime, "AsyncOpenAI", client_factory)
    assert await _query_role(
        request_data, prompts.DEEP_ANALYSIS, "分析实验", 6, tools,
    ) == "已有证据显示指标为 0.91。"
    assert tools.document_reads == tools.calls == 1
    assert len(requests) == 4


async def test_paper_check_uses_original_text_and_rejects_fabricated_quotes(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    text = "Background " * 100 + "Students manually annotated each item using a web tool."
    request_data.documents = [{"id": "paper", "name": "paper.pdf", "text": text}]
    tools = RunTools(request_data, asyncio.Queue())
    tools.remember([{"document_id": "paper", "page": "offset:0", "text": text[:100]}])

    async def check(request, role, content, max_turns):
        assert role == prompts.PAPER_CHECK and text in content
        return json.dumps({
            "answer": "Manual annotation",
            "evidence": [
                {"quote": "Students manually annotated each item", "claim": "manual"},
                {"quote": "Automatic annotation", "claim": "automatic"},
            ],
        })

    monkeypatch.setattr(runtime, "call_role", check)
    result = await runtime.check_paper(request_data, tools)
    assert len(result["evidence"]) == 1
    assert result["evidence"][0]["source_id"] == "S2"
    assert tools.sources[f"paper:offset:{text.index('Students')}"]["text"].startswith("Students")
    request_data.documents.append({"id": "other", "text": "unrelated"})
    assert await runtime.check_paper(request_data, tools) is None


async def test_research_comparison_validates_quotes_and_aligns_experiments(request_data, monkeypatch):
    from types import SimpleNamespace

    from research_agent.agent import prompts, runtime
    from research_agent.api import task_document

    request_data.prompt = "比较四篇论文的方法和实验结果"
    for index, split in enumerate(("test", "test", "validation", "")):
        text = f"ECG patient-level {split} AUROC {90 + index}%"
        request_data.documents.append(task_document(SimpleNamespace(
            id=f"paper-{index}", name=f"paper-{index}.pdf",
            pages=[{"number": 1, "text": "Introduction"}, {"number": 2, "text": text}],
        )))

    async def role(request, role, content, max_turns, tools=None, **kwargs):
        if role == prompts.SKILL_ROUTER:
            return '{"mode":"research","preferred_assignee":"deep_analysis"}'
        if role == prompts.PLANNER:
            return '{"steps":[]}' if request.task.reports else '{"steps":["比较实验"]}'
        if role == prompts.DEEP_ANALYSIS:
            experiments, findings = [], []
            for index, doc in enumerate(request.documents):
                await tools.invoke("read_document", {"document_id": doc["id"]})
                experiments.append({
                    "source_id": f"S{index + 1}", "quote": f"AUROC {90 + index}%",
                    "metric": "AUROC", "value": f"{90 + index}%", "unit": "%",
                    "dataset": "ECG", "split": ("test", "test", "validation", "test")[index],
                    "protocol": "patient-level",
                })
                findings.append({
                    "source_id": f"S{index + 1}", "quote": "ECG patient-level", "dimension": "方法",
                })
            experiments.append({**experiments[0], "value": "99%"})
            return json.dumps({"result": "a" * 5000, "experiments": experiments, "findings": findings})
        assert role == prompts.SUPERVISOR
        assert "evidence_warning" in content and "99%" not in content
        return "第一篇报告了 90% [[S1|AUROC 90%]]。第二篇 99% [[S2|AUROC 91%]]。[[S2|伪造引文]] [[S99|不存在的来源]]"

    monkeypatch.setattr(runtime, "call_role", role)
    events = [event async for event in run_agent(request_data)]
    answer = next(event["text"] for event in events if event["type"] == "delta")
    assert "可比性" not in answer and "同组" not in answer
    assert answer.count("数值不宜直接比较") == 1
    assert "ECG | — | patient-level" in answer
    assert "99%" not in answer and "伪造引文" not in answer
    assert "数值待核实" in answer
    assert "S99 引文未核实" in answer
    assert "/api/documents/paper-0/pages/2#:~:text=AUROC%2090%25" in answer
    assert "关键差异与原文" in answer
    assert len(request_data.task.reports[0]["experiments"]) == 4


async def test_recommendations_begin_with_one_focused_step(request_data, monkeypatch):
    from research_agent.agent import prompts

    steps = []
    request_data.prompt = "2026 年顶会有哪些一张 4090 能做的 Agent 研究方向？"
    request_data.memories = [{"kind": "direction", "content": "研究心电"}]

    async def fake_role(request, role, content, *args, **kwargs):
        if role == prompts.SKILL_ROUTER:
            return '{"mode":"research","search_scope":"broad","recommendations":true}'
        if role == prompts.PLANNER:
            assert '"available_step_slots": 1' in content
            assert "历史或长期记忆联想到的专题" in content
            return '{"steps":["验证三个单卡可行方向","额外检索心电论文"]}'
        if role == prompts.EXECUTOR:
            assert request.search_scope == "focused"
            steps.append(content)
            return '{"result":"三个方向和证据","remaining_steps":[]}'
        assert role == prompts.SUPERVISOR
        return "按一张卡可行性列出三个方向。"

    monkeypatch.setattr("research_agent.agent.runtime.call_role", fake_role)
    events = [event async for event in run_agent(request_data)]
    assert events[-1]["type"] == "done"
    assert len(steps) == 1 and steps[0].endswith("验证三个单卡可行方向")


@pytest.mark.parametrize("exhaust_model_turns", [False, True])
async def test_pdf_comparison_delegates_first_and_keeps_read_evidence_at_limits(
    request_data, monkeypatch, exhaust_model_turns,
):
    import fitz
    import httpx
    from openai import AsyncOpenAI

    from research_agent.agent import prompts, runtime
    from research_agent.documents import extract_document

    request_data.prompt = "对比附件两篇论文的方法、实验设置和局限。"
    request_data.settings.read_window_chars = 1000
    for name in ("Alpha", "Beta"):
        with fitz.open() as pdf:
            for _ in range(5):
                page = pdf.new_page()
                for row in range(25):
                    page.insert_text((48, 36 + row * 20), f"{name} method and public experiment " * 2)
            pages = extract_document(pdf.tobytes(), f"{name}.pdf")
        request_data.documents.append({
            "id": name, "name": f"{name}.pdf",
            "text": "\n".join(f"[第 {page.number} 页]\n{page.text}" for page in pages),
        })

    roles = []
    child_calls = 0
    closure_responses = []

    def model(http_request):
        nonlocal child_calls
        request = json.loads(http_request.content)
        system = request["messages"][0]["content"]
        messages = json.dumps(request["messages"], ensure_ascii=False)
        message = {"role": "assistant", "content": None}
        finish = "stop"
        if prompts.SKILL_ROUTER in system:
            roles.append("router")
            message["content"] = (
                '{"mode":"research","search_scope":"focused","preferred_assignee":"deep_analysis"}'
            )
        elif prompts.PLANNER in system:
            roles.append("planner")
            message["content"] = (
                '{"steps":[{"task":"比较两篇论文的原文证据","assignee":"supervisor"}]}'
                if child_calls == 0 else '{"steps":[]}'
            )
        elif prompts.DEEP_ANALYSIS in system:
            roles.append("specialist")
            names = {tool["function"]["name"] for tool in request.get("tools", [])}
            if names:
                child_calls += 1
                assert "read_document" in names
                if child_calls > 1:
                    tool_message = request["messages"][-1]
                    assert tool_message["role"] == "tool"
                    result = json.loads(tool_message["content"])
                    assert not result["is_error"]
                    result = json.loads(result["content"][0]["text"])
                    if result.get("reading_closed"):
                        closure_responses.append(result)
                if child_calls <= (12 if exhaust_model_turns else 7):
                    index = child_calls - 1
                    message["tool_calls"] = [{
                        "id": f"read_{child_calls}", "type": "function",
                        "function": {"name": "read_document", "arguments": json.dumps({
                            "document_id": ("Alpha", "Beta")[index % 2], "offset": index // 2 * 1000,
                        })},
                    }]
                    finish = "tool_calls"
            if finish == "stop":
                assert "Alpha method" in messages and "Beta method" in messages
                message["content"] = "Alpha 和 Beta 都用公开数据，S1 与 S2 支持方法对比。未读段落不作判断。"
        else:
            assert prompts.SUPERVISOR in system and prompts.EXECUTOR not in system
            roles.append("supervisor")
            assert "S1 与 S2 支持方法对比" in messages
            message["content"] = "两篇论文的对比结论，依据 S1 与 S2。"
        return httpx.Response(200, json={
            "id": "chat-test", "object": "chat.completion", "created": 1,
            "model": "deepseek-flash",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    def client_factory(**kwargs):
        kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(model))
        return AsyncOpenAI(**kwargs)

    monkeypatch.setattr(runtime, "AsyncOpenAI", client_factory)
    events = [event async for event in run_agent(request_data)]
    assert roles[:3] == ["router", "planner", "specialist"]
    assert roles[-2:] == ["planner", "supervisor"]
    assert child_calls == (12 if exhaust_model_turns else 8)
    assert closure_responses[0]["text"]
    assert closure_responses[1]["reading_closed"] and "text" not in closure_responses[1]
    assert not any(event["type"] == "error" for event in events)
    assert [event["text"] for event in events if event["type"] == "delta"] == [
        "两篇论文的对比结论，依据 S1 与 S2。",
    ]
    assert request_data.task.reports[0]["assignee"] == "deep_analysis"
    assert request_data.task.reports[0]["status"] == "completed"


@pytest.mark.parametrize("assignee", ["supervisor", "investigate"])
async def test_plan_dispatches_simple_and_complex_search_to_their_assignees(
    request_data, monkeypatch, assignee,
):
    from research_agent.agent import prompts, runtime

    executed = []

    async def role(request, prompt, content, max_turns, tools=None, **kwargs):
        if prompt == prompts.SKILL_ROUTER:
            return json.dumps({"mode": "research", "preferred_assignee": assignee})
        if prompt == prompts.PLANNER:
            return '{"steps":[]}' if executed else (
                '{"steps":[{"task":"查询并核实论文来源","assignee":"supervisor"}]}'
            )
        if prompt == prompts.INVESTIGATOR:
            executed.append("investigate")
            return "已核实各来源"
        if prompt == prompts.EXECUTOR:
            executed.append("supervisor")
            return '{"result":"已核实单一入口","remaining_steps":[]}'
        return "交付来源"

    monkeypatch.setattr(runtime, "call_role", role)
    events = [event async for event in run_agent(request_data)]
    assert executed == [assignee]
    assert sum(event.get("name") == "delegate_task" for event in events) == (assignee == "investigate")
    assert events[-1]["type"] == "done"


async def test_linked_clues_cross_check_before_finalizing_or_replanning(request_data, monkeypatch):
    from research_agent.agent import prompts

    request_data.prompt = "某年有人开创性观测彗星，同年一位不满二十岁的创业者创办出版社。公司叫什么？"
    request_data.settings.agent_search_call_limit = 9
    steps, queries = [], []

    async def search(query, count):
        queries.append(query)
        return [{"url": f"https://example.org/{query}", "title": f"Source {query}"}]

    async def role(request, role_prompt, content, max_turns, tools=None, **kwargs):
        if role_prompt == prompts.SKILL_ROUTER:
            return '{"mode":"general","search_scope":"focused","linked_clues":true,"recommendations":true}'
        if role_prompt == prompts.SUPERVISOR:
            assert "Arnoldo Mondadori Editore" in content and "未找到展览馆藏" in content
            return "Arnoldo Mondadori Editore"
        assert role_prompt == prompts.EXECUTOR
        steps.append(content)
        step = len(steps)
        if step == 1:
            monkeypatch.setattr(tools.provider, "search", search)
            assert tools.search_limit == 3 and tools.search_reserve_left == 0
            for index in range(3):
                assert not (await tools.invoke("search_web", {"query": f"publisher{index}"}))["is_error"]
            assert (await tools.invoke("search_web", {"query": "over-budget"}))["is_error"]
            return json.dumps({
                "result": "出版路线发现 1907 年候选",
                "clue_evidence": [{
                    "candidate": "1907", "clue": "不满二十岁的创业者", "status": "matched",
                    "sources": ["S1", "S999"],
                }],
                "remaining_steps": [],
            }, ensure_ascii=False)
        if step == 2:
            assert tools.search_limit == 6 and tools.search_calls == 3
            assert "出版路线发现 1907 年候选" not in content
            assert not (await tools.invoke("search_web", {"query": "astronomer"}))["is_error"]
            return '{"result":"天文路线发现 1864 年，但人名国籍有冲突","remaining_steps":[]}'
        if step == 3:
            assert tools.search_limit == 9
            assert "出版路线发现 1907 年候选" in content and "天文路线发现 1864 年" in content
            assert '"sources": ["S1"]' in content and "S999" not in content
            return '{"result":"核对 1907 年方法首创，候选为 Arnoldo Mondadori Editore","remaining_steps":["核对馆藏"]}'
        assert content.endswith("核对馆藏")
        return '{"result":"未找到展览馆藏","remaining_steps":[]}'

    monkeypatch.setattr("research_agent.agent.runtime.call_role", role)
    events = [event async for event in run_agent(request_data)]
    assert len(steps) == 4
    assert queries == ["publisher0", "publisher1", "publisher2", "astronomer"]
    assert [event["text"] for event in events if event["type"] == "delta"] == [
        "Arnoldo Mondadori Editore",
    ]


async def test_batch_search_deduplicates_and_charges_each_uncached_query(request_data, monkeypatch):
    request_data.settings.agent_search_call_limit = 2
    request_data.settings.agent_search_reserve = 0
    tools = RunTools(request_data, asyncio.Queue())
    calls = []

    async def search(query, count):
        calls.append((query, count))
        return [{"url": "https://example.org/source", "title": "Source"}]

    monkeypatch.setattr(tools.provider, "search", search)
    result = await tools.invoke("search_web", '{"queries":["one","one ","two","three"]}')
    assert result["is_error"] and calls == []
    result = await tools.invoke("search_web", '{"queries":["one","two","three"]}')
    payload = json.loads(result["content"][0]["text"])
    assert [len(query["results"]) for query in payload["queries"]] == [1, 0]
    assert payload["errors"][0]["query"] == "three"
    assert calls == [("one", 3), ("two", 3)] and tools.search_calls == 2
    assert not (await tools.invoke("search_web", '{"query":"one","count":3}'))["is_error"]
    assert len(calls) == 2


async def test_batch_search_caps_candidates_across_queries(request_data, monkeypatch):
    tools = RunTools(request_data, asyncio.Queue())

    async def search(query, count):
        return [
            {"url": f"https://example.org/{query}/{index}", "title": f"{query} {index}"}
            for index in range(count)
        ]

    monkeypatch.setattr(tools.provider, "search", search)
    result = await tools.invoke("search_web", '{"queries":["a","b","c"],"count":10}')
    payload = json.loads(result["content"][0]["text"])
    assert [len(query["results"]) for query in payload["queries"]] == [3, 3, 2]
    assert not payload["errors"] and len(tools.sources) == 30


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
    assert read.is_enabled(None, None)
    retry = await read.on_invoke_tool(None, '{"document_id":"mine"}')
    stopped = json.loads(retry)
    assert not stopped["is_error"]
    assert json.loads(stopped["content"][0]["text"])["reason"] == "no_progress"
    reviewer_read = next(tool for tool in tools.functions() if tool.name == "read_document")
    assert reviewer_read.is_enabled(None, None)
    result = await reviewer_read.on_invoke_tool(None, '{"document_id":"mine"}')
    assert "Results and discussion" in result
    assert reviewer_read.is_enabled(None, None)
    assert json.loads(json.loads(result)["content"][0]["text"])["reason"] == "all_read"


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
    assert read.is_enabled(None, None)
    final_window = json.loads(json.loads(result)["content"][0]["text"])
    retry = json.loads(await read.on_invoke_tool(None, '{"document_id":"mine","offset":6000}'))
    payload = json.loads(retry["content"][0]["text"])
    assert not retry["is_error"]
    if read_full_documents:
        assert payload["text"] == "a" * 1000
    else:
        assert final_window["reading_closed"] and final_window["next_offset"] is None
        assert payload["reason"] == "window_limit" and payload["unread_content"]
        assert "text" not in payload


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


_DSML_RESPONSE = (
    '<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name="read_source">'
    '<｜｜DSML｜｜ parameter name="document_id" string="true">paper</｜｜DSML｜｜ parameter>'
    '</｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>'
)


@pytest.mark.parametrize("recovers", [True, False])
async def test_supervisor_recovers_dsml_in_final_answer_without_replaying_it(
    request_data, monkeypatch, recovers,
):
    from types import SimpleNamespace

    from research_agent.agent import prompts, runtime

    attempts = []

    async def run(agent, **kwargs):
        attempts.append(agent.model_settings.extra_body["thinking"]["type"])
        assert not agent.tools
        assert "｜｜DSML｜｜" not in kwargs["input"]
        text = "两篇论文的结论与证据。" if len(attempts) == 2 and recovers else _DSML_RESPONSE
        return SimpleNamespace(final_output=text, new_items=[])

    monkeypatch.setattr(runtime.Runner, "run", run)
    if recovers:
        assert await _query_role(
            request_data, prompts.SUPERVISOR, "两篇 PDF 的有效证据", 1,
        ) == "两篇论文的结论与证据。"
    else:
        with pytest.raises(runtime.AgentFailure, match="未能生成有效答复"):
            await _query_role(request_data, prompts.SUPERVISOR, "两篇 PDF 的有效证据", 1)
    assert attempts == ["enabled", "disabled"]


async def test_tool_role_recovery_keeps_real_document_evidence(request_data, monkeypatch):
    import httpx
    from openai import AsyncOpenAI

    from research_agent.agent import prompts, runtime

    request_data.documents = [{"id": "paper", "name": "论文.pdf", "text": "来自论文的有效证据"}]
    tools = RunTools(request_data, asyncio.Queue())
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        message = {"role": "assistant", "content": None}
        finish = "stop"
        if len(calls) == 1:
            message["tool_calls"] = [{
                "id": "read_1", "type": "function",
                "function": {"name": "read_document", "arguments": '{"document_id":"paper"}'},
            }]
            finish = "tool_calls"
        elif len(calls) == 2:
            message["content"] = _DSML_RESPONSE
        else:
            contents = json.dumps(body["messages"], ensure_ascii=False)
            assert "来自论文的有效证据" in contents and "｜｜DSML｜｜" not in contents
            assert any(tool["function"]["name"] == "read_document" for tool in body["tools"])
            message["content"] = "根据论文原文完成分析。"
        return httpx.Response(200, json={
            "id": "chat-dsml-test", "object": "chat.completion", "created": 1,
            "model": "deepseek-flash",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    def client_factory(**kwargs):
        kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return AsyncOpenAI(**kwargs)

    monkeypatch.setattr(runtime, "AsyncOpenAI", client_factory)
    assert await _query_role(
        request_data, prompts.DEEP_ANALYSIS, "阅读附件", 4, tools,
    ) == "根据论文原文完成分析。"
    assert len(calls) == 3 and tools.document_reads == 1


async def test_persisted_dsml_assistant_message_does_not_enter_followup_context(request_data):
    request_data.history = [
        {"role": "user", "content": "分别介绍两篇论文"},
        {"role": "assistant", "content": _DSML_RESPONSE},
        {"role": "assistant", "content": "已经确认的数据来自公开实验。"},
    ]
    context = await context_for(request_data, asyncio.Queue())
    assert "分别介绍两篇论文" in context and "已经确认的数据来自公开实验" in context
    assert "｜｜DSML｜｜" not in context
    assert request_data.history[1]["content"] == _DSML_RESPONSE


async def test_search_previews_keep_research_evidence_available_locally(request_data, monkeypatch):
    tools = RunTools(request_data, asyncio.Queue())
    text = "a" * 1500 + "关键实验数字是 85.78。" + "z" * 8500
    calls = []

    async def search(query, count):
        calls.append(query)
        return [{"url": "https://example.org/paper", "title": "Paper", "text": text}]

    monkeypatch.setattr(tools.provider, "search", search)
    result = await tools.invoke("search_web", {"query": "paper"})
    candidate = json.loads(result["content"][0]["text"])[0]
    assert len(candidate["text"]) == candidate["next_offset"] == 1000
    read = await tools.invoke("read_source", {
        "source_id": candidate["source_id"], "offset": candidate["next_offset"],
    })
    excerpt = json.loads(read["content"][0]["text"])
    assert "关键实验数字是 85.78" in excerpt["text"]
    assert excerpt["next_offset"] == 7000
    assert calls == ["paper"] and tools.search_calls == 1 and tools.fetch_calls == 0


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
    blocked = await tools.invoke("delegate_task", {"task_type": "review", "task": "全篇检查"})
    assert blocked["is_error"] and not calls
    await tools.dispatch("delegate_task", {
        "task_type": "review", "task": "核对草稿数字",
        "review_claims": [{"claim": "AUROC 为 0.85", "impact": "会改变模型排名"}],
    })
    _, passed_tools, deny = calls[0]
    assert passed_tools is not tools and passed_tools.sources is tools.sources
    assert "search_web" in deny and "read_document" not in deny and "delegate_task" in deny


async def test_synthesis_runs_only_for_named_independent_artifact(request_data, monkeypatch):
    from research_agent.agent import prompts, runtime

    calls = []

    async def role(request, prompt, content, max_turns, tools=None, **kwargs):
        assert prompt == prompts.SYNTHESIZER and "证据矩阵.csv" in content
        calls.append(content)
        if len(calls) > 1:
            await tools.dispatch("create_file", {"name": "证据矩阵.csv", "content": "source,finding"})
        return "已整理证据"

    monkeypatch.setattr(runtime, "call_role", role)
    tools = RunTools(request_data, asyncio.Queue())
    common = {"task_type": "synthesize", "task": "整理证据"}
    assert (await tools.invoke("delegate_task", common))["is_error"]
    assert calls == []
    args = {**common, "deliverable": {"name": "证据矩阵.csv", "purpose": "后续研究引用"}}
    assert (await tools.invoke("delegate_task", args))["is_error"]
    assert not (await tools.invoke("delegate_task", args))["is_error"]
    assert tools.artifacts[0]["name"] == "证据矩阵.csv"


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


async def test_context_note_embeddings_are_reused_within_a_workspace(request_data, monkeypatch):
    from research_agent.agent.context_store import append_notes, load_relevant_notes
    from research_agent.retrieval import KnowledgeStore

    request_data.settings.embedding_api_key = "test"
    request_data.settings.embedding_base_url = "https://example.org"
    request_data.settings.embedding_model = "test"
    append_notes(request_data.workspace, [
        {"type": "fact", "content": "ECG dataset size is 250000", "evidence": "250000"},
        {"type": "fact", "content": "Validation preceded testing", "evidence": "Validation"},
    ])
    batches = []

    async def embed(self, texts):
        batches.append(texts)
        return [[1, 1] for _ in texts]

    monkeypatch.setattr(KnowledgeStore, "_embed", embed)
    await load_relevant_notes(request_data, 4000)
    await load_relevant_notes(request_data, 4000)
    assert len(batches) == 1 and len(batches[0]) == 3
    request_data.prompt = "重新比较 ECG 实验"
    await load_relevant_notes(request_data, 4000)
    assert batches[-1] == [request_data.prompt]
    assert len(batches) == 2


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
