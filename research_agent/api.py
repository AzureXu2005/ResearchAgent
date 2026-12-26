"""Authenticated application API. Ownership is checked before every resource access."""

import asyncio
import json
import logging
from html import escape
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from research_agent.auth import current_user, database
from research_agent.jobs import TERMINAL
from research_agent.models import (
    Artifact,
    Clarification,
    Conversation,
    ConversationTask,
    Document,
    Memory,
    MemoryProvenance,
    Message,
    Run,
    RunEvent,
    Skill,
    SkillResource,
    User,
    new_id,
)
from research_agent.retrieval import KnowledgeStore
from research_agent.scratch import ScratchSpace
from research_agent.skills import MAX_PACKAGE_BYTES, builtin_skills, parse_package
from research_agent.storage import FileStore, StorageError
from research_agent.word import DOCX_MEDIA_TYPE, decode_docx

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["workspace"])


def owned(db, model, resource_id, user_id):
    resource = db.get(model, resource_id)
    if not resource or resource.user_id != user_id:
        raise HTTPException(404, "资源不存在")
    return resource


def public(resource, fields):
    return {field: getattr(resource, field) for field in fields.split()}


def document_data(doc):
    return public(doc, "id name scope status error created_at chunk_count")


def artifact_data(artifact):
    data = {**public(artifact, "id name media_type"), "url": f"/api/artifacts/{artifact.id}"}
    if artifact.media_type == "application/vnd.jgraph.mxfile":
        from defusedxml import ElementTree

        data["preview_url"] = ElementTree.fromstring(artifact.content).get("data-preview-url")
    return data


class ConversationInput(BaseModel):
    title: str = Field(default="新研究", max_length=160)


class RunInput(BaseModel):
    message: str = Field(min_length=1, max_length=16000)
    resume_task: bool = False
    document_ids: list[str] = Field(default_factory=list, max_length=10)
    skill_ids: list[str] = Field(default_factory=list, max_length=5)
    disabled_builtin_skill_ids: list[str] = Field(default_factory=list, max_length=10)


class MemoryInput(BaseModel):
    kind: Literal["preference", "project", "direction", "fact"]
    content: str = Field(min_length=1, max_length=2000)


class AnswerInput(BaseModel):
    question_id: str
    answer: str = Field(min_length=1, max_length=4000)


@router.get("/conversations")
def conversations(user: User = Depends(current_user), db: Session = Depends(database)):
    return [
        public(row, "id title created_at")
        for row in db.scalars(
            select(Conversation)
            .where(Conversation.user_id == user.id)
            .order_by(Conversation.created_at.desc())
            .limit(200)
        )
    ]


@router.post("/conversations", status_code=201)
def create_conversation(
    body: ConversationInput, user: User = Depends(current_user), db: Session = Depends(database)
):
    conversation = Conversation(user_id=user.id, title=body.title.strip() or "新研究")
    db.add(conversation)
    db.commit()
    return public(conversation, "id title created_at")


@router.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str, user: User = Depends(current_user), db: Session = Depends(database)
):
    conversation = owned(db, Conversation, conversation_id, user.id)
    messages = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at, Message.id)
    ).all()
    artifacts = db.scalars(
        select(Artifact).where(Artifact.conversation_id == conversation_id)
    ).all()
    active = db.scalar(
        select(Run).where(
            Run.conversation_id == conversation_id, Run.status.in_(["queued", "running", "waiting"])
        )
    )
    runs = db.scalars(
        select(Run).where(Run.conversation_id == conversation_id).order_by(Run.created_at.desc())
    ).all()
    return {
        **public(conversation, "id title created_at"),
        "messages": [public(row, "id role content created_at") for row in messages],
        "artifacts": [artifact_data(row) for row in artifacts],
        "active_run": public(active, "id status error") if active else None,
        "runs": [public(run, "id status error created_at") for run in runs],
    }


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str, user: User = Depends(current_user), db: Session = Depends(database)
):
    conversation = owned(db, Conversation, conversation_id, user.id)
    runs = db.scalars(select(Run).where(Run.conversation_id == conversation_id)).all()
    if any(run.status not in TERMINAL for run in runs):
        raise HTTPException(409, "请先停止正在运行的任务")
    run_ids = [run.id for run in runs]
    db.execute(delete(ConversationTask).where(ConversationTask.conversation_id == conversation_id))
    db.execute(delete(Clarification).where(Clarification.run_id.in_(run_ids)))
    db.execute(delete(RunEvent).where(RunEvent.run_id.in_(run_ids)))
    db.execute(delete(Run).where(Run.conversation_id == conversation_id))
    db.execute(delete(Message).where(Message.conversation_id == conversation_id))
    db.execute(delete(Artifact).where(Artifact.conversation_id == conversation_id))
    db.delete(conversation)
    db.commit()
    return {"ok": True}


@router.get("/conversations/{conversation_id}/task")
def get_conversation_task(
    conversation_id: str, user: User = Depends(current_user), db: Session = Depends(database),
):
    owned(db, Conversation, conversation_id, user.id)
    row = db.get(ConversationTask, conversation_id)
    return row.state if row else None


def task_document(doc: Document) -> dict:
    parts = []
    page_ranges = []
    position = 0
    for page in doc.pages:
        heading = f"[第 {page['number']} 页]\n"
        start = position + len(heading)
        page_ranges.append((start, start + len(page["text"]), page["number"]))
        part = heading + page["text"] + "\n" + page.get("warning", "")
        parts.append(part)
        position += len(part) + 2
    return {
        "id": doc.id, "name": doc.name, "text": "\n\n".join(parts),
        "page_ranges": page_ranges,
    }


def task_skill(db: Session, skill: Skill) -> dict:
    return {
        **public(skill, "id name description content"),
        "files": {
            row.path: {"content": row.content, "size": row.size}
            for row in db.scalars(select(SkillResource).where(SkillResource.skill_id == skill.id))
        },
    }


@router.post("/conversations/{conversation_id}/runs", status_code=202)
async def create_run(
    conversation_id: str,
    body: RunInput,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    settings = request.app.state.settings
    conversation = owned(db, Conversation, conversation_id, user.id)
    if not body.message.strip():
        raise HTTPException(422, "请输入问题")
    if not settings.deepseek_api_key and not request.app.state.jobs.runner:
        raise HTTPException(503, "尚未配置 DEEPSEEK_API_KEY，请在本地 .env 中配置后重启服务。")
    # This synchronous check+insert runs without an await in our single API event loop.
    # A unique constraint/queue lease is required before switching to multiple workers.
    if db.scalar(
        select(Run).where(
            Run.conversation_id == conversation_id, Run.status.in_(["queued", "running", "waiting"])
        )
    ):
        raise HTTPException(409, "本对话已有正在运行的任务")
    active_count = db.scalar(
        select(func.count())
        .select_from(Run)
        .where(Run.user_id == user.id, Run.status.in_(["queued", "running", "waiting"]))
    )
    if active_count >= 3:
        raise HTTPException(429, "最多同时提交三个任务，请等待已有任务完成")
    saved = db.get(ConversationTask, conversation_id)
    if body.resume_task and not saved:
        raise HTTPException(409, "本对话暂无可接续的研究任务")
    documents = []
    for document_id in dict.fromkeys(body.document_ids):
        doc = owned(db, Document, document_id, user.id)
        if doc.status != "ready":
            raise HTTPException(409, f"文档 {doc.name} 尚未处理完成")
        documents.append(task_document(doc))
    skills = [dict(skill) for skill in builtin_skills()]
    for sid in dict.fromkeys(body.skill_ids):
        if sid.startswith("builtin:"):
            if not any(s["id"] == sid for s in skills):
                raise HTTPException(404, "技能不存在")
            continue
        row = owned(db, Skill, sid, user.id)
        skills.append(task_skill(db, row))
    skills = [s for s in skills if s.get("id") not in body.disabled_builtin_skill_ids]
    history = [
        public(row, "role content")
        for row in db.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at, Message.id)
        )
    ][conversation.summarized_messages :]
    if conversation.title == "新研究":
        conversation.title = body.message.strip()[:80]
    run = Run(user_id=user.id, conversation_id=conversation_id)
    db.add(run)
    db.add(Message(conversation_id=conversation_id, role="user", content=body.message.strip()))
    db.commit()
    owner_id = user.id
    session_factory = request.app.state.session_factory

    async def search_knowledge(query: str):
        with session_factory() as session:
            ready_ids = set(
                session.scalars(
                    select(Document.id).where(
                        Document.user_id == owner_id,
                        Document.scope == "knowledge",
                        Document.status == "ready",
                    )
                )
            )
        if not ready_ids:
            return []
        results = await KnowledgeStore(settings).search(owner_id, query)
        return [row for row in results if row["document_id"] in ready_ids]

    from research_agent.agent import AgentRequest
    from research_agent.agent.task_state import TaskState

    workspace = settings.data_dir.resolve() / "workspaces" / user.id / conversation_id
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        ScratchSpace(workspace).touch()
    except OSError:
        logger.warning("Could not update scratch workspace timestamp")
    agent_request = AgentRequest(
        user_id=user.id,
        conversation_id=conversation_id,
        prompt=body.message.strip(),
        history=history,
        summary=conversation.summary,
        memories=[],
        skills=skills,
        documents=documents,
        workspace=workspace,
        settings=settings,
        knowledge_search=search_knowledge,
        previous_task=TaskState(**saved.state) if saved else None,
        resume_task=body.resume_task,
        document_ids=body.document_ids,
        skill_ids=body.skill_ids,
        disabled_builtin_skill_ids=body.disabled_builtin_skill_ids,
    )

    def restore_resources(task: TaskState) -> set[str]:
        with session_factory() as session:
            ready_ids = set(session.scalars(select(Document.id).where(
                Document.user_id == owner_id, Document.status == "ready",
            )))
            if not body.document_ids:
                agent_request.documents = [
                    task_document(session.get(Document, doc_id))
                    for doc_id in task.document_ids if doc_id in ready_ids
                ]
            if not body.skill_ids:
                agent_request.skill_ids = []
                for skill_id in task.skill_ids:
                    if skill_id.startswith("builtin:"):
                        agent_request.skill_ids.append(skill_id)
                        continue
                    skill = session.get(Skill, skill_id)
                    if skill and skill.user_id == owner_id:
                        agent_request.skills.append(task_skill(session, skill))
                        agent_request.skill_ids.append(skill_id)
            disabled = list(dict.fromkeys(
                task.disabled_builtin_skill_ids + agent_request.disabled_builtin_skill_ids
            ))
            agent_request.disabled_builtin_skill_ids = disabled
            agent_request.skills = [skill for skill in agent_request.skills if skill.get("id") not in disabled]
            return ready_ids

    agent_request.restore_resources = restore_resources

    async def ask_user(values: dict):
        return await request.app.state.jobs.ask(run.id, agent_request, values)

    agent_request.ask_user = ask_user

    async def remember(items: list[dict]):
        from research_agent.memory import remember_explicit

        return remember_explicit(session_factory, owner_id, agent_request.prompt, items)

    agent_request.remember = remember
    request.app.state.jobs.start(run.id, request.app.state.jobs.execute(run.id, agent_request))
    return public(run, "id status")


@router.get("/runs/{run_id}")
def get_run(run_id: str, user: User = Depends(current_user), db: Session = Depends(database)):
    run = owned(db, Run, run_id, user.id)
    pending = db.scalar(
        select(Clarification).where(
            Clarification.run_id == run_id, Clarification.status == "pending"
        )
    )
    return {
        **public(run, "id status error"),
        "question": public(pending, "id question reason options") if pending else None,
    }


@router.post("/runs/{run_id}/answers")
async def answer_question(
    run_id: str,
    body: AnswerInput,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    run = owned(db, Run, run_id, user.id)
    question = db.get(Clarification, body.question_id)
    if not question or question.run_id != run_id:
        raise HTTPException(404, "问题不存在")
    if question.status != "pending" or run.status != "waiting":
        raise HTTPException(409, "问题已回答或任务已经结束")
    answer = body.answer.strip()
    if not answer:
        raise HTTPException(422, "请选择候选项或输入你的回答")
    future = request.app.state.jobs.answers.get(question.id)
    if future is None or future.done():
        raise HTTPException(409, "等待状态已失效，请重新提交任务")
    question.answer, question.status = answer, "answered"
    clarification = f"补充信息（{question.question}）：{answer}"
    db.add(
        Message(
            conversation_id=run.conversation_id,
            role="user",
            content=clarification,
        )
    )
    task = db.get(ConversationTask, run.conversation_id)
    if task and task.run_id == run_id:
        requirements = list(dict.fromkeys([*task.state.get("requirements", []), clarification]))
        task.state = {**task.state, "requirements": requirements}
    db.commit()
    future.set_result(answer)
    return {"ok": True}


@router.get("/runs/{run_id}/trace")
def get_trace(
    run_id: str, after: int = 0, user: User = Depends(current_user), db: Session = Depends(database)
):
    owned(db, Run, run_id, user.id)
    rows = db.scalars(
        select(RunEvent)
        .where(RunEvent.run_id == run_id, RunEvent.id > after)
        .order_by(RunEvent.id)
        .limit(1000)
    ).all()
    return [{**row.data, "seq": row.id} for row in rows]


@router.post("/runs/{run_id}/cancel")
async def cancel_run(
    run_id: str,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    owned(db, Run, run_id, user.id)
    await request.app.state.jobs.cancel(run_id)
    return {"ok": True}


@router.get("/runs/{run_id}/events")
async def run_events(
    run_id: str,
    request: Request,
    after: int = 0,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    owned(db, Run, run_id, user.id)
    factory = request.app.state.session_factory
    try:
        cursor = max(0, after, int(request.headers.get("last-event-id", "0")))
    except ValueError:
        raise HTTPException(422, "无效事件序号") from None

    async def stream():
        nonlocal cursor
        heartbeat = 0
        while not await request.is_disconnected():
            with factory() as session:
                events = session.scalars(
                    select(RunEvent)
                    .where(RunEvent.run_id == run_id, RunEvent.id > cursor)
                    .order_by(RunEvent.id)
                    .limit(200)
                ).all()
                run = session.get(Run, run_id)
                terminal = run is None or run.status in TERMINAL
            for event in events:
                cursor = event.id
                data = json.dumps({**event.data, "seq": event.id}, ensure_ascii=False)
                yield f"id: {event.id}\ndata: {data}\n\n"
            if terminal and len(events) < 200:
                break
            heartbeat += 1
            if heartbeat % 30 == 0:
                yield ": heartbeat\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/documents")
def documents(user: User = Depends(current_user), db: Session = Depends(database)):
    return [
        document_data(row)
        for row in db.scalars(
            select(Document).where(Document.user_id == user.id).order_by(Document.created_at.desc())
        )
    ]


@router.post("/documents", status_code=202)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    scope: Literal["knowledge", "attachment"] = Form(...),
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    if not 1 <= len(files) <= 10:
        raise HTTPException(422, "每批支持 1–10 个文件")
    total = db.scalar(select(func.count()).select_from(Document).where(Document.user_id == user.id))
    if total + len(files) > 200:
        raise HTTPException(409, "本地版本每个用户最多保存 200 份文档，请先删除不需要的文档")
    settings = request.app.state.settings
    saved_paths = []
    rows = []
    try:
        for file in files:
            name = Path((file.filename or "document").replace("\\", "/")).name
            if len(name) > 240 or Path(name).suffix.lower() not in {
                ".pdf",
                ".txt",
                ".md",
                ".markdown",
            }:
                raise HTTPException(422, "请上传 PDF、Markdown 或 TXT，文件名最多 240 个字符")
            data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
            if not data or len(data) > settings.max_upload_mb * 1024 * 1024:
                raise HTTPException(413, f"文件不能为空且不得超过 {settings.max_upload_mb} MB")
            document_id = new_id()
            folder = settings.data_dir.resolve() / "uploads" / user.id
            path = folder / (document_id + Path(name).suffix.lower())
            saved_paths.append(path)
            await asyncio.to_thread(FileStore(settings).put, path, data)
            row = Document(
                id=document_id,
                user_id=user.id,
                name=name,
                scope=scope,
                path=str(path),
                status="uploaded",
            )
            db.add(row)
            rows.append(row)
        db.commit()
    except BaseException as exc:
        db.rollback()
        for path in saved_paths:
            try:
                await asyncio.to_thread(FileStore(settings).delete, path)
            except (OSError, StorageError):
                logger.warning("Upload rollback could not delete original: %s", path.name)
        if isinstance(exc, StorageError):
            raise HTTPException(503, str(exc)) from None
        raise
    finally:
        for file in files:
            await file.close()
    for row in rows:
        request.app.state.jobs.start(f"doc:{row.id}", request.app.state.jobs.ingest(row.id))
    return [document_data(row) for row in rows]


@router.post("/documents/{document_id}/index", status_code=202)
async def retry_document(
    document_id: str,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    doc = owned(db, Document, document_id, user.id)
    if doc.status in {"processing", "indexing", "uploaded", "deleting"}:
        raise HTTPException(409, "文档正在处理中")
    doc.status, doc.error = "uploaded", None
    db.commit()
    request.app.state.jobs.start(f"doc:{doc.id}", request.app.state.jobs.ingest(doc.id))
    return document_data(doc)


@router.get("/documents/{document_id}/pages/{number}")
def document_page(
    document_id: str, number: int, user: User = Depends(current_user),
    db: Session = Depends(database),
):
    doc = owned(db, Document, document_id, user.id)
    page = next((p for p in doc.pages if p["number"] == number), None)
    if page is None or doc.status != "ready":
        raise HTTPException(404, "页面不存在")
    title = escape(doc.name) + f" · 第 {number} 页"
    return HTMLResponse(
        f'<meta charset="utf-8"><title>{title}</title><h2>{title}</h2>'
        f'<pre style="white-space:pre-wrap">{escape(page["text"])}</pre>',
        headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"},
    )


@router.get("/documents/{document_id}/download")
def download_document(
    document_id: str,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    doc = owned(db, Document, document_id, user.id)
    try:
        return original_download(FileStore(request.app.state.settings), Path(doc.path), doc.name)
    except FileNotFoundError:
        raise HTTPException(404, "原始文件不存在") from None


def original_download(store: FileStore, path: Path, name: str) -> Response:
    try:
        data = store.read(path)
    except StorageError as exc:
        raise HTTPException(503, str(exc)) from None
    return Response(
        data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}"},
    )


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    doc = owned(db, Document, document_id, user.id)
    if doc.status in {"uploaded", "processing", "indexing", "deleting"}:
        raise HTTPException(409, "请等待文档处理完成")
    settings = request.app.state.settings
    previous_status = doc.status
    doc.status = "deleting"
    db.commit()
    # Remove remote vectors first; failed cleanup keeps the record visible for retry.
    if doc.scope == "knowledge" and (previous_status == "ready" or settings.qdrant_url):
        try:
            await KnowledgeStore(settings).delete(user.id, doc.id)
        except Exception:
            doc.status, doc.error = "failed", "远程索引删除失败，请检查 Qdrant 配置后重试删除。"
            db.commit()
            raise HTTPException(503, doc.error) from None
    try:
        await asyncio.to_thread(FileStore(settings).delete, Path(doc.path))
    except (StorageError, OSError):
        doc.status, doc.error = "failed", "原始文件删除失败，请稍后重试。"
        db.commit()
        raise HTTPException(503, doc.error) from None
    db.delete(doc)
    db.commit()
    return {"ok": True}


@router.get("/skills")
def skills(user: User = Depends(current_user), db: Session = Depends(database)):
    return [
        {k: s[k] for k in ("id", "name", "description", "builtin", "source_url")}
        for s in builtin_skills()
    ] + [
        public(row, "id name description created_at")
        for row in db.scalars(
            select(Skill).where(Skill.user_id == user.id).order_by(Skill.created_at.desc())
        )
    ]


@router.post("/skills", status_code=201)
async def upload_skill(
    request: Request,
    file: UploadFile = File(...),
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    count = db.scalar(select(func.count()).select_from(Skill).where(Skill.user_id == user.id))
    if count >= 50:
        raise HTTPException(409, "最多保存 50 个 Skills")
    try:
        data = await file.read(MAX_PACKAGE_BYTES + 1)
        parsed = parse_package(data, file.filename or "")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    finally:
        await file.close()
    if db.scalar(select(Skill).where(Skill.user_id == user.id, Skill.name == parsed["name"])):
        raise HTTPException(409, "同名 Skill 已存在，请先删除旧版本")
    if parsed["name"] in {s["name"] for s in builtin_skills()}:
        raise HTTPException(409, "名称与内置技能相同，请修改上传技能的 name")
    row = Skill(user_id=user.id, **{key: parsed[key] for key in ("name", "description", "content")})
    db.add(row)
    db.flush()
    # Keep the original package, including binary resources and upstream metadata.
    archive_folder = request.app.state.settings.data_dir.resolve() / "skills" / user.id
    archive_path = archive_folder / (row.id + Path(file.filename or "SKILL.md").suffix.lower())
    try:
        await asyncio.to_thread(FileStore(request.app.state.settings).put, archive_path, data)
    except StorageError as exc:
        db.rollback()
        raise HTTPException(503, str(exc)) from None
    try:
        db.add_all(
            [
                SkillResource(skill_id=row.id, path=path, **resource)
                for path, resource in parsed["files"].items()
            ]
        )
        db.commit()
    except Exception:
        db.rollback()
        try:
            await asyncio.to_thread(FileStore(request.app.state.settings).delete, archive_path)
        except (OSError, StorageError):
            logger.warning("Skill rollback could not delete original: %s", archive_path.name)
        raise
    return public(row, "id name description created_at")


@router.delete("/skills/{skill_id}")
def delete_skill(
    skill_id: str,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    row = owned(db, Skill, skill_id, user.id)
    folder = request.app.state.settings.data_dir / "skills" / user.id
    for suffix in (".md", ".zip"):
        path = folder / (row.id + suffix)
        try:
            FileStore(request.app.state.settings).delete(path)
        except (OSError, StorageError):
            raise HTTPException(503, "技能原件删除失败，请稍后重试。") from None
    db.execute(delete(SkillResource).where(SkillResource.skill_id == skill_id))
    db.delete(row)
    db.commit()
    return {"ok": True}


@router.get("/skills/{skill_id}/download")
def download_skill(
    skill_id: str,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    row = owned(db, Skill, skill_id, user.id)
    folder = request.app.state.settings.data_dir / "skills" / user.id
    store = FileStore(request.app.state.settings)
    for suffix in (".zip", ".md"):
        path = folder / (row.id + suffix)
        try:
            return original_download(store, path, row.name + suffix)
        except FileNotFoundError:
            continue
    raise HTTPException(404, "旧技能未保留原始包，请重新上传以保留完整原件。")


@router.get("/memories")
def memories(user: User = Depends(current_user), db: Session = Depends(database)):
    return [
        {
            **public(row, "id kind content"),
            "source": (
                db.get(MemoryProvenance, row.id).source
                if db.get(MemoryProvenance, row.id)
                else "manual"
            ),
        }
        for row in db.scalars(
            select(Memory).where(Memory.user_id == user.id).order_by(Memory.created_at.desc())
        )
    ]


@router.post("/memories", status_code=201)
async def create_memory(
    body: MemoryInput, request: Request,
    user: User = Depends(current_user), db: Session = Depends(database),
):
    if not body.content.strip():
        raise HTTPException(422, "记忆内容不能为空")
    count = db.scalar(select(func.count()).select_from(Memory).where(Memory.user_id == user.id))
    if count >= 30:
        raise HTTPException(409, "最多保留 30 条长期记忆，请先清理旧记忆")
    row = Memory(user_id=user.id, kind=body.kind, content=body.content.strip())
    db.add(row)
    db.commit()
    request.app.state.jobs.queue_memory_sync(user.id)
    return public(row, "id kind content")


@router.delete("/memories/{memory_id}")
async def delete_memory(
    memory_id: str, request: Request,
    user: User = Depends(current_user), db: Session = Depends(database),
):
    row = owned(db, Memory, memory_id, user.id)
    db.execute(delete(MemoryProvenance).where(MemoryProvenance.memory_id == memory_id))
    db.delete(row)
    db.commit()
    request.app.state.jobs.queue_memory_sync(user.id)
    return {"ok": True}


@router.patch("/memories/{memory_id}")
async def edit_memory(
    memory_id: str,
    body: MemoryInput,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    row = owned(db, Memory, memory_id, user.id)
    if not body.content.strip():
        raise HTTPException(422, "记忆内容不能为空")
    row.kind, row.content = body.kind, body.content.strip()
    db.execute(delete(MemoryProvenance).where(MemoryProvenance.memory_id == memory_id))
    db.commit()
    request.app.state.jobs.queue_memory_sync(user.id)
    return {**public(row, "id kind content"), "source": "manual"}


@router.get("/artifacts/{artifact_id}")
def get_artifact(
    artifact_id: str,
    download: bool = False,
    user: User = Depends(current_user),
    db: Session = Depends(database),
):
    artifact = owned(db, Artifact, artifact_id, user.id)
    disposition = "attachment" if download or artifact.media_type != "image/svg+xml" else "inline"
    # HTML artifacts are files to download, never active pages on the application origin.
    media_type = (
        "application/octet-stream" if artifact.media_type == "text/html" else artifact.media_type
    )
    return Response(
        decode_docx(artifact.content) if artifact.media_type == DOCX_MEDIA_TYPE else artifact.content,
        media_type=media_type,
        headers={
            "Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(artifact.name)}",
            "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'",
            "X-Content-Type-Options": "nosniff",
        },
    )
