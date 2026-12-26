"""Behavior-level tests: auth, tenant isolation, ingestion, replay, and recovery."""

import asyncio
import io
import json
import os
import time

import pytest
from docx import Document as WordDocument
from fastapi.testclient import TestClient

from research_agent.agent.tools import RunTools
from research_agent.api_usage import record_attempt
from research_agent.config import Settings
from research_agent.main import create_app
from research_agent.models import Conversation, ConversationTask, Document, Message, Run
from research_agent.scratch import ScratchSpace
from research_agent.word import DOCX_MEDIA_TYPE


async def successful_runner(request):
    yield {"type": "status", "stage": "planning", "message": "规划中"}
    yield {
        "type": "artifact",
        "id": "untrusted-model-id",
        "name": "流程.svg",
        "media_type": "image/svg+xml",
        "content": '<svg xmlns="http://www.w3.org/2000/svg"><text>Example</text></svg>',
    }
    yield {"type": "delta", "text": "这是测试适配器返回的回答。"}
    yield {"type": "done"}


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        _env_file=None, data_dir=tmp_path, database_url=f"sqlite:///{tmp_path / 'test.db'}"
    )
    return create_app(settings, runner=successful_runner)


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


def register(client, email="alice@example.com"):
    response = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "password": "correct horse battery",
            "name": "研究者",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def create_conversation(client):
    result = client.post("/api/conversations", json={})
    assert result.status_code == 201
    return result.json()["id"]


def wait_document(client, document_id):
    for _ in range(80):
        row = next(row for row in client.get("/api/documents").json() if row["id"] == document_id)
        if row["status"] in {"ready", "failed"}:
            return row
        time.sleep(0.02)
    pytest.fail("Document did not settle")


def test_drawio_preview_is_delivered_in_artifact_event(client, app):
    preview = "https://app.diagrams.net/#Rsample"

    async def runner(request):
        yield {
            "type": "artifact",
            "name": "model.drawio",
            "content": f'<mxGraphModel data-preview-url="{preview}"><root/></mxGraphModel>',
        }
        yield {"type": "delta", "text": "图已生成。"}

    app.state.jobs.runner = runner
    register(client)
    conversation = create_conversation(client)
    response = client.post(f"/api/conversations/{conversation}/runs", json={"message": "绘图"})
    assert response.status_code == 202
    run_id = response.json()["id"]
    stream = client.get(f"/api/runs/{run_id}/events").text
    events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: ")]
    artifact = next(event for event in events if event["type"] == "artifact")
    assert artifact["preview_url"] == preview


def test_run_trace_persists_provider_attempts(client, app):
    async def runner(request):
        record_attempt("deepseek.search")
        record_attempt("deepseek.search")
        yield {"type": "delta", "text": "已完成。"}

    app.state.jobs.runner = runner
    register(client)
    conversation_id = create_conversation(client)
    run_id = client.post(f"/api/conversations/{conversation_id}/runs", json={
        "message": "检索论文",
    }).json()["id"]
    client.get(f"/api/runs/{run_id}/events")
    events = client.get(f"/api/runs/{run_id}/trace").json()
    usage = next(event for event in events if event["type"] == "api_usage")
    assert usage["phase"] == "foreground"
    assert usage["usage"] == {"deepseek.search": {"attempts": 2}}


def test_html_artifact_is_downloaded_with_original_utf8_content(client, app):
    html = '<!DOCTYPE html><meta charset="utf-8"><h1>研究报告</h1><script>void 0</script>'

    async def runner(request):
        queue = asyncio.Queue()
        tools = RunTools(request, queue)
        result = await tools.invoke("create_file", {"name": "研究报告.html", "content": html})
        assert not result["is_error"]
        while not queue.empty():
            yield queue.get_nowait()
        yield {"type": "delta", "text": "报告已生成。"}

    app.state.jobs.runner = runner
    register(client)
    conversation = create_conversation(client)
    run = client.post(
        f"/api/conversations/{conversation}/runs", json={"message": "交付 HTML 报告"}
    )
    assert run.status_code == 202
    stream = client.get(f"/api/runs/{run.json()['id']}/events").text
    events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: ")]
    artifact = next(event for event in events if event["type"] == "artifact")
    assert artifact["name"] == "研究报告.html"
    assert artifact["media_type"] == "text/html"
    response = client.get(artifact["url"])
    assert response.content == html.encode("utf-8")
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["content-disposition"].startswith("attachment;")
    assert response.headers["content-security-policy"].startswith("sandbox;")


def test_explicit_word_request_downloads_the_mcp_result(client, app, monkeypatch):
    from research_agent.agent import prompts

    answer = "# 核心结论\n\n- **降低推理延迟**\n\n| 方法 | 效果 |\n| --- | --- |\n| 缓存 | 减少计算 |"

    async def answer_role(request, role, content, *args, **kwargs):
        if role == prompts.SKILL_ROUTER:
            return '{"mode":"general","skills":[],"diagram":false}'
        return answer

    app.state.jobs.runner = None
    app.state.settings.deepseek_api_key = "fake-key"
    monkeypatch.setattr("research_agent.agent.runtime.call_role", answer_role)
    user = register(client)
    conversation = create_conversation(client)

    def run_events(message):
        response = client.post(
            f"/api/conversations/{conversation}/runs", json={"message": message}
        )
        assert response.status_code == 202, response.text
        stream = client.get(f"/api/runs/{response.json()['id']}/events").text
        return [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: ")]

    events = run_events("请把结论整理成 Word 文档")
    artifact = next(event for event in events if event["type"] == "artifact")
    assert artifact["name"].endswith(".docx")
    assert "content" not in artifact
    response = client.get(artifact["url"])
    assert response.headers["content-type"] == DOCX_MEDIA_TYPE
    assert response.headers["content-disposition"].startswith("attachment;")
    word = WordDocument(io.BytesIO(response.content))
    assert [paragraph.text for paragraph in word.paragraphs] == ["核心结论", "降低推理延迟"]
    assert word.tables[0].cell(1, 1).text == "减少计算"

    workspace = app.state.settings.data_dir / "workspaces" / user["id"] / conversation
    scratch = ScratchSpace(workspace)
    scratch.write("draft.txt", "过期的中间草稿")
    old = time.time() - 8 * 86400
    os.utime(scratch.root, (old, old))
    assert app.state.jobs.clean_scratch() == 1
    assert not scratch.root.exists()
    assert client.get(artifact["url"]).content == response.content

    events = run_events("再解释一下 Word 与 PDF 的区别。")
    assert not any(
        event["type"] == "artifact" or event.get("name") == "DOCX MCP" for event in events
    )
    assert events[-1]["status"] == "completed"


def test_scratch_cleanup_preserves_waiting_conversation_and_persistent_notes(client, app):
    user = register(client)
    conversation = create_conversation(client)
    workspace = app.state.settings.data_dir / "workspaces" / user["id"] / conversation
    workspace.mkdir(parents=True)
    notes = workspace / "context-notes.jsonl"
    notes.write_text("{}", encoding="utf-8")
    scratch = ScratchSpace(workspace)
    scratch.write("p.tsv", "paper")
    old = time.time() - 8 * 86400
    os.utime(scratch.root, (old, old))
    with app.state.session_factory() as db:
        run = Run(user_id=user["id"], conversation_id=conversation, status="waiting")
        db.add(run)
        db.commit()
        assert app.state.jobs.clean_scratch() == 0
        assert scratch.files() == ["p.tsv"]
        run.status = "completed"
        db.commit()
    assert app.state.jobs.clean_scratch() == 1
    assert notes.exists()


def test_auth_sessions_are_revoked_and_cross_site_writes_rejected(client):
    assert client.get("/api/conversations").status_code == 401
    user = register(client)
    assert "password_hash" not in user
    token = client.cookies.get("research_session")
    assert client.get("/api/auth/me").json()["email"] == "alice@example.com"
    assert (
        client.post(
            "/api/conversations", json={}, headers={"Origin": "https://evil.example"}
        ).status_code
        == 403
    )
    assert client.post("/api/auth/logout").status_code == 200
    client.cookies.set("research_session", token)
    assert client.get("/api/auth/me").status_code == 401
    assert (
        client.post(
            "/api/auth/login", json={"email": "alice@example.com", "password": "wrong"}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/auth/login",
            json={"email": "alice@example.com", "password": "correct horse battery"},
        ).status_code
        == 200
    )


def test_run_replay_persistence_and_tenant_isolation(client):
    register(client)
    conversation = create_conversation(client)
    result = client.post(f"/api/conversations/{conversation}/runs", json={"message": "测试问题"})
    assert result.status_code == 202, result.text
    run_id = result.json()["id"]
    events_text = client.get(f"/api/runs/{run_id}/events").text
    events = [
        json.loads(line[6:]) for line in events_text.splitlines() if line.startswith("data: ")
    ]
    assert [event["type"] for event in events] == ["status", "artifact", "delta", "done"]
    assert events[-1]["status"] == "completed"
    assert client.get(f"/api/runs/{run_id}/events?after={events[-1]['seq']}").text == ""
    detail = client.get(f"/api/conversations/{conversation}").json()
    assert [msg["role"] for msg in detail["messages"]] == ["user", "assistant"]
    artifact_id = detail["artifacts"][0]["id"]
    assert artifact_id != "untrusted-model-id"
    assert (
        client.get(f"/api/artifacts/{artifact_id}")
        .headers["content-security-policy"]
        .startswith("sandbox")
    )
    client.post("/api/auth/logout")
    register(client, "bob@example.com")
    for path in [
        f"conversations/{conversation}",
        f"runs/{run_id}",
        f"runs/{run_id}/events",
        f"artifacts/{artifact_id}",
    ]:
        assert client.get(f"/api/{path}").status_code == 404
    assert client.delete(f"/api/conversations/{conversation}").status_code == 404
    assert client.get("/api/conversations").json() == []


def test_evidence_page_is_escaped_and_user_scoped(client):
    register(client)
    upload = client.post(
        "/api/documents", data={"scope": "attachment"},
        files={"files": ("paper.txt", b"AUROC 90% <script>alert(1)</script>")},
    )
    doc_id = upload.json()[0]["id"]
    assert wait_document(client, doc_id)["status"] == "ready"
    url = f"/api/documents/{doc_id}/pages/1"
    page = client.get(url)
    assert page.status_code == 200
    assert "AUROC 90%" in page.text and "&lt;script&gt;" in page.text
    assert client.get(f"/api/documents/{doc_id}/pages/2").status_code == 404
    register(client, "other@example.com")
    assert client.get(url).status_code == 404


def test_documents_skills_memories_and_scopes(client):
    register(client)
    upload = client.post(
        "/api/documents",
        data={"scope": "attachment"},
        files=[
            (
                "files",
                ("paper.md", "# Methods\n\nThis is our ECG method.".encode(), "text/markdown"),
            ),
            ("files", ("other.txt", b"Another document.", "text/plain")),
        ],
    )
    assert upload.status_code == 202
    doc_id = upload.json()[0]["id"]
    assert wait_document(client, doc_id)["status"] == "ready"
    assert client.get(f"/api/documents/{doc_id}/download").content.startswith(b"# Methods")
    knowledge = client.post(
        "/api/documents",
        data={"scope": "knowledge"},
        files={"files": ("knowledge.txt", b"A meaningful research result.")},
    )
    failed = wait_document(client, knowledge.json()[0]["id"])
    assert failed["status"] == "failed" and "QDRANT" in failed["error"]
    skill = client.post(
        "/api/skills",
        files={
            "file": (
                "SKILL.md",
                b"---\nname: ecg-review\ndescription: ECG research review\n---\nCompare the methods and datasets.",
            )
        },
    )
    assert skill.status_code == 201, skill.text
    memory = client.post("/api/memories", json={"kind": "direction", "content": "心电自监督学习"})
    assert memory.status_code == 201
    ids = (doc_id, skill.json()["id"], memory.json()["id"])
    client.post("/api/auth/logout")
    register(client, "bob@example.com")
    conversation = create_conversation(client)
    assert (
        client.post(
            f"/api/conversations/{conversation}/runs",
            json={"message": "read", "document_ids": [doc_id]},
        ).status_code
        == 404
    )
    for kind, resource_id in zip(["documents", "skills", "memories"], ids):
        assert not [r for r in client.get(f"/api/{kind}").json() if not r.get("builtin")]
        assert client.delete(f"/api/{kind}/{resource_id}").status_code == 404


def test_invalid_batch_rolls_back_files_and_database(client, app):
    register(client)
    response = client.post(
        "/api/documents",
        data={"scope": "attachment"},
        files=[
            ("files", ("fine.txt", b"Useful text")),
            ("files", ("evil.exe", b"binary")),
        ],
    )
    assert response.status_code == 422
    assert client.get("/api/documents").json() == []
    assert not list(app.state.settings.data_dir.glob("uploads/*/*"))


def test_cancel_active_run_and_reject_duplicate(client, app):
    async def waiting_runner(request):
        yield {"type": "status", "stage": "planning", "message": "working"}
        await asyncio.sleep(30)
        yield {"type": "done"}

    app.state.jobs.runner = waiting_runner
    register(client)
    conversation = create_conversation(client)
    run = client.post(f"/api/conversations/{conversation}/runs", json={"message": "wait"}).json()
    assert (
        client.post(
            f"/api/conversations/{conversation}/runs", json={"message": "again"}
        ).status_code
        == 409
    )
    assert client.delete(f"/api/conversations/{conversation}").status_code == 409
    assert client.post(f"/api/runs/{run['id']}/cancel").status_code == 200
    assert client.get(f"/api/runs/{run['id']}").json()["status"] == "cancelled"
    assert '"type": "done"' in client.get(f"/api/runs/{run['id']}/events").text
    assert client.delete(f"/api/conversations/{conversation}").status_code == 200


def test_restart_marks_stale_jobs_interrupted(client, app):
    user = register(client)
    conversation = create_conversation(client)
    with app.state.session_factory() as db:
        run = Run(user_id=user["id"], conversation_id=conversation, status="running")
        doc = Document(
            user_id=user["id"], name="old.pdf", scope="knowledge", status="indexing", path="missing"
        )
        db.add_all([run, doc])
        db.commit()
        run_id, doc_id = run.id, doc.id
    app.state.jobs.recover()
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "interrupted"
    assert wait_document(client, doc_id)["status"] == "failed"


def test_research_task_resumes_after_restart_and_long_history_compaction(tmp_path, monkeypatch):
    from research_agent.agent import prompts, runtime

    settings = Settings(
        _env_file=None, data_dir=tmp_path, database_url=f"sqlite:///{tmp_path / 'resume.db'}",
        deepseek_api_key="test", context_budget_chars=12000,
    )
    actions = []
    opening_goal = "调研公开算法，硬约束是不使用私有数据"
    revision = "修正口径，只比较公开样本，并导出证据矩阵 CSV"
    first_step, second_step = "核对公开数据", "比较算法表现"

    async def role(request, prompt, content, max_turns, tools=None, **kwargs):
        if prompt == prompts.COMPACTOR:
            actions.append("compact")
            return "通用讨论摘要"
        if prompt == prompts.SKILL_ROUTER:
            if request.prompt == "检查一件无关的事":
                return '{"mode":"general","search_scope":"focused","task_relation":"new"}'
            if request.prompt == revision:
                return '{"mode":"research","task_relation":"revise"}'
            return '{"mode":"research","task_relation":"new"}'
        if prompt == prompts.PLANNER:
            if request.prompt == revision:
                assert '"status": "needs_review"' in content
                return '{"steps":["比较算法表现"]}'
            assert request.prompt == opening_goal
            return json.dumps({"steps": [first_step, second_step]}, ensure_ascii=False)
        if prompt == prompts.EXECUTOR:
            async def search(query, count):
                return [{"url": f"https://example.org/{query}", "text": f"evidence for {query}"}]

            monkeypatch.setattr(tools.provider, "search", search)
            if content.endswith(first_step):
                actions.append("first")
                await tools.invoke("search_web", {"query": "datasets"})
                return json.dumps({
                    "result": "确认公开数据来源 S1", "user_constraints": ["不使用私有数据"],
                    "remaining_steps": [second_step],
                }, ensure_ascii=False)
            assert content.endswith(second_step)
            if request.prompt == opening_goal:
                await tools.invoke("search_web", {"query": "partial"})
                await asyncio.Event().wait()
            assert "不使用私有数据" in content and "确认公开数据来源 S1" in content
            assert request.documents[0]["name"] == "数据约束.txt"
            assert tools.sources["https://example.org/partial"]["source_id"] == "S2"
            if request.prompt == "继续":
                actions.append("resumed")
                await tools.invoke("search_web", {"query": "comparison"})
                assert tools.sources["https://example.org/comparison"]["source_id"] == "S3"
            if request.prompt == revision:
                artifact = await tools.invoke("delegate_task", {
                    "task_type": "synthesize", "task": "将已核对的证据整理为 CSV",
                    "deliverable": {"name": "证据矩阵.csv", "purpose": "供后续比较使用"},
                })
                assert not artifact["is_error"]
            return '{"result":"已比较公开样本","remaining_steps":[]}'
        if prompt == prompts.SYNTHESIZER:
            await tools.invoke("create_file", {"name": "证据矩阵.csv", "content": "source,result"})
            return "证据矩阵已创建。"
        if prompt in (prompts.CONTEXT_NOTE, prompts.MEMORY):
            return '{"items":[]}'
        return "已完成。"

    monkeypatch.setattr(runtime, "call_role", role)
    initial = create_app(settings)
    with TestClient(initial) as client:
        user = register(client)
        conversation = create_conversation(client)
        endpoint = f"/api/conversations/{conversation}"
        with initial.state.session_factory() as db:
            doc = Document(
                user_id=user["id"], name="数据约束.txt", scope="attachment",
                status="ready", path="data-constraints.txt",
                pages=[{"number": 1, "text": "使用公开样本。"}],
            )
            db.add(doc)
            db.commit()
            document_id = doc.id
        first_id = client.post(f"{endpoint}/runs", json={
            "message": opening_goal, "document_ids": [document_id],
        }).json()["id"]
        for _ in range(250):
            state = client.get(f"{endpoint}/task").json()
            if (
                state and state["active_step"] == {"task": second_step, "assignee": "supervisor"}
                and len(state["sources"]) == 2
            ):
                break
            time.sleep(0.02)
        else:
            pytest.fail("The active step and its evidence were not checkpointed")
        assert state["reports"][0]["step"] == first_step
        cookies = dict(client.cookies)

    # Recreate the state seen after abrupt process exit, before the new worker recovers.
    with initial.state.session_factory() as db:
        db.get(Run, first_id).status = "running"
        row = db.get(ConversationTask, conversation)
        row.state = {**row.state, "status": "running", "active_step": second_step}
        db.add_all([
            Message(conversation_id=conversation, role=role_name, content=f"第{index}轮 " + "材料" * 700)
            for index in range(25) for role_name in ("user", "assistant")
        ])
        db.commit()

    restarted = create_app(settings)
    with TestClient(restarted, cookies=cookies) as client:
        assert client.get(f"/api/runs/{first_id}").json()["status"] == "interrupted"
        assert client.get(f"{endpoint}/task").json()["status"] == "interrupted"
        for message in ("继续", revision, "检查一件无关的事"):
            run = client.post(f"{endpoint}/runs", json={"message": message}).json()
            assert '"status": "completed"' in client.get(f"/api/runs/{run['id']}/events").text
        state = client.get(f"{endpoint}/task").json()
        assert state["id"] == row.state["id"]
        assert state["status"] == "completed" and not state["pending"] and not state["active_step"]
        assert revision in state["requirements"]
        assert state["constraints"] == ["不使用私有数据"]
        assert actions.count("first") == actions.count("resumed") == 1
        assert actions.count("compact") > 1
        assert state["artifacts"][0]["name"] == "证据矩阵.csv"
        assert client.get(state["artifacts"][0]["url"]).text == "source,result"
        with restarted.state.session_factory() as db:
            assert db.get(Conversation, conversation).summarized_messages > 0
        client.cookies.clear()
        register(client, email="other@example.com")
        assert client.get(f"{endpoint}/task").status_code == 404
        client.cookies.clear()
        client.cookies.update(cookies)
        assert client.delete(endpoint).status_code == 200
        assert client.get(f"{endpoint}/task").status_code == 404


def test_model_failure_is_not_success_and_does_not_expose_secrets(client, app):
    async def failed_runner(request):
        raise RuntimeError("secret-key-do-not-expose")
        yield

    app.state.jobs.runner = failed_runner
    register(client)
    conversation = create_conversation(client)
    run = client.post(f"/api/conversations/{conversation}/runs", json={"message": "test"}).json()
    response = client.get(f"/api/runs/{run['id']}/events")
    assert "secret-key" not in response.text
    assert '"status": "failed"' in response.text
    messages = client.get(f"/api/conversations/{conversation}").json()["messages"]
    assert len(messages) == 2
    assert messages[-1]["role"] == "assistant"
    assert "本次研究未完成" in messages[-1]["content"]
    assert "secret-key" not in messages[-1]["content"]


def test_specific_error_survives_terminal_state_and_reload(client, app):
    async def failed_runner(request):
        yield {"type": "error", "message": "复核达到轮次上限，已保留执行轨迹。"}

    app.state.jobs.runner = failed_runner
    register(client)
    conversation = create_conversation(client)
    run = client.post(f"/api/conversations/{conversation}/runs", json={"message": "test"}).json()
    client.get(f"/api/runs/{run['id']}/events")
    saved = client.get(f"/api/runs/{run['id']}").json()
    assert saved["status"] == "failed"
    assert saved["error"] == "复核达到轮次上限，已保留执行轨迹。"
    messages = client.get(f"/api/conversations/{conversation}").json()["messages"]
    assert "复核达到轮次上限" in messages[-1]["content"]


def test_missing_model_returns_actionable_error(client, app):
    register(client)
    app.state.jobs.runner = None
    conversation = create_conversation(client)
    response = client.post(f"/api/conversations/{conversation}/runs", json={"message": "test"})
    assert response.status_code == 503 and "DEEPSEEK_API_KEY" in response.text


def test_memory_edit_and_tenant_isolation(client):
    register(client)
    row = client.post("/api/memories", json={"kind": "direction", "content": "ECG"}).json()
    update = client.patch(
        f"/api/memories/{row['id']}", json={"kind": "project", "content": "ECG self-supervision"}
    )
    assert update.status_code == 200 and update.json()["source"] == "manual"
    client.post("/api/auth/logout")
    register(client, "other@example.com")
    assert (
        client.patch(
            f"/api/memories/{row['id']}", json={"kind": "project", "content": "overwrite"}
        ).status_code
        == 404
    )


def test_zip_skill_is_owned_and_available_to_selected_run(client, app):
    import io
    import zipfile

    package = io.BytesIO()
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr(
            "SKILL.md",
            "---\nname: zip-review\ndescription: method review\n---\nRead references/method.md",
        )
        archive.writestr("references/method.md", "Check independent test data")
    register(client)
    result = client.post("/api/skills", files={"file": ("review.zip", package.getvalue())})
    assert result.status_code == 201

    async def capture(request):
        skill = next(s for s in request.skills if s["name"] == "zip-review")
        assert skill["files"]["references/method.md"]["content"] == "Check independent test data"
        assert sum(bool(s.get("builtin")) for s in request.skills) == 3
        yield {"type": "delta", "text": "ok"}

    app.state.jobs.runner = capture
    conversation = create_conversation(client)
    run = client.post(
        f"/api/conversations/{conversation}/runs",
        json={"message": "review", "skill_ids": [result.json()["id"]]},
    ).json()
    assert '"status": "completed"' in client.get(f"/api/runs/{run['id']}/events").text
    assert client.delete(f"/api/skills/{result.json()['id']}").status_code == 200


def test_uploads_keep_extensions_and_legacy_repair_is_idempotent(client, app):
    from pathlib import Path

    from research_agent.maintenance import restore_upload_extensions

    register(client)
    result = client.post(
        "/api/documents",
        data={"scope": "attachment"},
        files={"files": ("paper.txt", b"original bytes")},
    ).json()[0]
    wait_document(client, result["id"])
    with app.state.session_factory() as db:
        doc = db.get(Document, result["id"])
        path = Path(doc.path)
        assert path.suffix == ".txt"
        legacy = path.with_suffix("")
        path.rename(legacy)
        doc.path = str(legacy)
        db.commit()
    assert restore_upload_extensions(app.state.settings, app.state.session_factory) == 1
    assert path.read_bytes() == b"original bytes"
    assert restore_upload_extensions(app.state.settings, app.state.session_factory) == 0


def test_human_question_resume_freeform_and_trace_ownership(client, app):
    async def questioning_runner(request):
        answer = await request.ask_user(
            {
                "question": "要分析哪一篇论文？",
                "reason": "当前没有可识别的文档。",
                "options": ["给出标题", "给出链接"],
            }
        )
        yield {"type": "delta", "text": f"继续分析：{answer}"}

    app.state.jobs.runner = questioning_runner
    register(client)
    conversation = create_conversation(client)
    run = client.post(f"/api/conversations/{conversation}/runs", json={"message": "分析它"}).json()
    for _ in range(60):
        state = client.get(f"/api/runs/{run['id']}").json()
        if state["status"] == "waiting":
            break
        time.sleep(0.02)
    assert state["question"]["options"] == ["给出标题", "给出链接"]
    question_id = state["question"]["id"]
    body = {"question_id": question_id, "answer": "请分析我随后提供的自定义题目"}
    assert client.post(f"/api/runs/{run['id']}/answers", json=body).status_code == 200
    events = client.get(f"/api/runs/{run['id']}/events").text
    assert "clarification_answered" in events and '"status": "completed"' in events
    assert client.post(f"/api/runs/{run['id']}/answers", json=body).status_code == 409
    trace = client.get(f"/api/runs/{run['id']}/trace").json()
    assert any(event["type"] == "clarification" for event in trace)
    assert "自定义题目" in client.get(f"/api/conversations/{conversation}").text
    client.post("/api/auth/logout")
    register(client, "bob@example.com")
    assert client.post(f"/api/runs/{run['id']}/answers", json=body).status_code == 404
    assert client.get(f"/api/runs/{run['id']}/trace").status_code == 404


def test_waiting_question_can_be_cancelled(client, app):
    async def questioning_runner(request):
        await request.ask_user(
            {"question": "哪个？", "reason": "必须确定对象", "options": ["A", "B"]}
        )
        yield {"type": "delta", "text": "should not finish"}

    app.state.jobs.runner = questioning_runner
    register(client)
    conversation = create_conversation(client)
    run = client.post(f"/api/conversations/{conversation}/runs", json={"message": "wait"}).json()
    for _ in range(60):
        state = client.get(f"/api/runs/{run['id']}").json()
        if state["status"] == "waiting":
            break
        time.sleep(0.02)
    assert client.post(f"/api/runs/{run['id']}/cancel").status_code == 200
    assert client.get(f"/api/runs/{run['id']}").json()["status"] == "cancelled"
    assert not app.state.jobs.answers


def test_run_excludes_disabled_builtin_skills(client, app):
    register(client)
    conversation_id = create_conversation(client)
    seen = []

    async def inspect(request):
        seen.extend(s["name"] for s in request.skills)
        yield {"type": "delta", "text": "ok"}
        yield {"type": "done"}

    app.state.jobs.runner = inspect
    result = client.post(
        f"/api/conversations/{conversation_id}/runs",
        json={
            "message": "分析论文",
            "disabled_builtin_skill_ids": ["builtin:literature-review"],
        },
    )
    assert result.status_code == 202
    for _ in range(50):
        if seen:
            break
        time.sleep(0.02)
    assert seen == ["drawio", "scientific-critical-thinking"]
