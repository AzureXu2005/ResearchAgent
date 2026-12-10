"""Tracked local jobs with durable event replay and explicit restart recovery.

This worker runs in the API process: start one uvicorn worker. A remote queue is
intentionally outside the local version's scope. Every task is tracked and cancelled
on shutdown; persisted running jobs are marked interrupted on the next startup.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select

from research_agent.api_usage import collect_api_usage
from research_agent.documents import Page, chunk_pages, extract_document
from research_agent.memory_index import (
    MemoryIndex,
    keyword_memories,
    memory_context,
    memory_snapshot,
)
from research_agent.models import (
    Artifact,
    Clarification,
    Conversation,
    ConversationTask,
    Document,
    Message,
    Run,
    RunEvent,
)
from research_agent.retrieval import KnowledgeStore
from research_agent.scratch import prune_scratch
from research_agent.word import DOCX_MEDIA_TYPE, MAX_ARTIFACT_CHARS, decode_docx

logger = logging.getLogger(__name__)
TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


class JobManager:
    def __init__(self, settings, session_factory, runner=None):
        self.settings = settings
        self.sessions = session_factory
        self.runner = runner
        self.tasks: dict[str, asyncio.Task] = {}
        self.semaphore = asyncio.Semaphore(settings.max_concurrent_runs)
        self.ingest_semaphore = asyncio.Semaphore(2)
        self.answers: dict[str, asyncio.Future] = {}
        self.memory_locks: dict[str, asyncio.Lock] = {}
        self.memory_index = MemoryIndex(settings)
        self.memory_index_locks: dict[str, asyncio.Lock] = {}

    def recover(self):
        with self.sessions() as db:
            for run in db.scalars(
                select(Run).where(Run.status.in_(["queued", "running", "waiting"]))
            ):
                run.status = "interrupted"
                run.error = "服务重启中断了任务，请重新提交。"
                task = db.get(ConversationTask, run.conversation_id)
                if task and task.run_id == run.id:
                    task.state = {**task.state, "status": "interrupted"}
                db.add(RunEvent(run_id=run.id, data={"type": "error", "message": run.error}))
                db.add(RunEvent(run_id=run.id, data={"type": "done", "status": "interrupted"}))
            for question in db.scalars(
                select(Clarification).where(Clarification.status == "pending")
            ):
                question.status = "interrupted"
            for doc in db.scalars(
                select(Document).where(
                    Document.status.in_(["uploaded", "processing", "indexing", "deleting"])
                )
            ):
                doc.status = "failed"
                doc.error = "服务重启中断了处理，请重试。"
            db.commit()

    def start(self, key, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks[key] = task
        task.add_done_callback(lambda done: self.tasks.pop(key, None))

    async def cancel(self, key):
        task = self.tasks.get(key)
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def clean_scratch(self):
        with self.sessions() as db:
            rows = db.execute(
                select(Run.user_id, Run.conversation_id).where(
                    Run.status.in_(["queued", "running", "waiting"])
                )
            )
            active = {(user_id, conversation_id) for user_id, conversation_id in rows}
        return prune_scratch(
            self.settings.data_dir.resolve() / "workspaces",
            self.settings.scratch_retention_days,
            active,
        )

    async def maintain_scratch(self):
        while True:
            try:
                self.clean_scratch()
            except Exception as exc:
                logger.warning("Scratch cleanup failed: %s", type(exc).__name__)
            await asyncio.sleep(3600)

    def emit(self, run_id: str, event: dict):
        from datetime import datetime, timezone

        event = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
        with self.sessions() as db:
            db.add(RunEvent(run_id=run_id, data=event))
            db.commit()

    def set_run(self, run_id, status, error=None):
        with self.sessions() as db:
            run = db.get(Run, run_id)
            if run:
                run.status, run.error = status, error
                db.commit()

    def save_task_state(self, run_id, request, state):
        with self.sessions() as db:
            run = db.get(Run, run_id)
            if (
                not run or run.status not in {"running", "waiting"}
                or run.conversation_id != request.conversation_id or run.user_id != request.user_id
            ):
                return
            row = db.get(ConversationTask, run.conversation_id)
            if row is None:
                row = ConversationTask(conversation_id=run.conversation_id)
                db.add(row)
            row.run_id = run_id
            row.state = state.snapshot()
            db.commit()

    @asynccontextmanager
    async def track_api_usage(self, run_id, phase):
        with collect_api_usage() as counts:
            try:
                yield
            finally:
                if counts:
                    try:
                        self.emit(run_id, {"type": "api_usage", "phase": phase, "usage": dict(counts)})
                    except Exception:
                        logger.warning("Could not persist run API usage")

    async def tracked_background(self, run_id, phase, job, *args):
        async with self.track_api_usage(run_id, phase):
            await job(*args)

    async def update_memory(self, request):
        from research_agent.agent.runtime import remember_after_reply

        saved = removed = 0
        try:
            from research_agent.memory import consolidate_memories

            lock = self.memory_locks.setdefault(request.user_id, asyncio.Lock())
            async with lock, asyncio.timeout(90):
                saved = await remember_after_reply(request)
                if saved:
                    removed = await consolidate_memories(self.sessions, request)
        except Exception:
            logger.warning("Background memory update failed")
        if (saved or removed) and self.memory_index.configured:
            await self.sync_memory_index(request.user_id)

    def queue_memory_sync(self, user_id: str):
        if self.memory_index.configured:
            self.start(f"memory-index:{uuid4()}", self.sync_memory_index(user_id))

    async def sync_memory_index(self, user_id: str):
        lock = self.memory_index_locks.setdefault(user_id, asyncio.Lock())
        try:
            async with asyncio.timeout(30), lock:
                await self.memory_index.sync_and_search(
                    user_id, memory_snapshot(self.sessions, user_id),
                )
        except Exception as exc:
            logger.warning("Memory index synchronization deferred: %s", type(exc).__name__)

    async def load_memories(self, user_id: str, query: str) -> list[dict]:
        if self.memory_index.configured:
            lock = self.memory_index_locks.setdefault(user_id, asyncio.Lock())
            try:
                async with asyncio.timeout(8), lock:
                    ranked = await self.memory_index.sync_and_search(
                        user_id, memory_snapshot(self.sessions, user_id), query,
                    )
                    # CRUD may commit while the remote query is in flight.
                    current = {row["id"]: row for row in memory_snapshot(self.sessions, user_id)}
                    return memory_context([row for row in ranked if current.get(row["id"]) == row])
            except Exception as exc:
                logger.info("Memory vector lookup skipped: %s", type(exc).__name__)
        return memory_context(keyword_memories(memory_snapshot(self.sessions, user_id), query))

    async def update_context(self, request, final_text):
        from research_agent.agent.runtime import remember_context_after_reply

        try:
            async with asyncio.timeout(75):
                await remember_context_after_reply(request, final_text)
        except Exception:
            logger.warning("Background context notes update failed")

    async def execute(self, run_id: str, request):
        text_parts: list[str] = []
        failed = False
        completed = False
        failure_message = None
        terminal_status = "failed"
        try:
            async with self.semaphore:
                self.set_run(run_id, "running")
                request.persist_task = lambda state: self.save_task_state(run_id, request, state)
                from research_agent.agent import run_agent

                runner = self.runner or run_agent
                async with self.track_api_usage(run_id, "foreground"), self.active_timeout(request):
                    request.memories = await self.load_memories(request.user_id, request.prompt)
                    async for event in runner(request):
                        kind = event.get("type")
                        if kind == "done":
                            continue  # Durable terminal state is committed by this worker.
                        if kind == "delta":
                            text_parts.append(str(event.get("text", "")))
                        elif kind == "error":
                            failed = True
                            failure_message = str(event.get("message", "任务失败"))
                        elif kind == "context":
                            with self.sessions() as db:
                                conversation = db.get(Conversation, request.conversation_id)
                                conversation.summary = event["summary"]
                                conversation.summarized_messages += event["compressed_messages"]
                                db.commit()
                            continue
                        elif kind == "artifact":
                            event = self.save_artifact(request, event, run_id=run_id)
                        self.emit(run_id, event)
                if not failed and not text_parts:
                    raise ValueError("模型没有返回有效回答，请重试。")
                completed = not failed
                terminal_status = "completed" if completed else "failed"
        except asyncio.CancelledError:
            terminal_status, failure_message = "cancelled", "任务已取消"
            self.emit(run_id, {"type": "status", "stage": "cancelled", "message": "任务已取消"})
        except TimeoutError:
            failure_message = "服务请求超时，已保存本轮可用结果与执行轨迹。"
            self.emit(
                run_id, {"type": "error", "message": "服务请求超时，已保存本轮可用结果与执行轨迹。"}
            )
        except Exception:
            # Provider exception strings can contain credentials, prompts, or URLs.
            # Only log exception class; never return raw provider errors to the browser.
            logger.warning("Agent run failed", extra={"run_id": run_id}, exc_info=False)
            failure_message = "任务执行失败，请检查服务配置或稍后重试。"
            self.emit(
                run_id, {"type": "error", "message": "任务执行失败，请检查服务配置或稍后重试。"}
            )
        finally:
            with self.sessions() as db:
                run = db.get(Run, run_id)
                run.status, run.error = terminal_status, failure_message
                task = db.get(ConversationTask, request.conversation_id)
                if task and task.run_id == run_id:
                    if run.status == "completed" and request.task_finished:
                        status = "open" if task.state.get("pending") else "completed"
                    else:
                        status = "interrupted"
                    task.state = {**task.state, "status": status}
                if text_parts:
                    suffix = (
                        "\n\n> 本次任务未完成，以上为部分输出。"
                        if run.status != "completed"
                        else ""
                    )
                    db.add(
                        Message(
                            conversation_id=request.conversation_id,
                            role="assistant",
                            content="".join(text_parts) + suffix,
                        )
                    )
                elif run.status == "failed":
                    db.add(
                        Message(
                            conversation_id=request.conversation_id,
                            role="assistant",
                            content=f"本次研究未完成：{run.error}\n\n"
                            "已完成步骤与工具结果保存在执行轨迹中。你可以重新提交继续研究。",
                        )
                    )
                db.add(RunEvent(run_id=run_id, data={"type": "done", "status": run.status}))
                db.commit()

        if completed and text_parts:
            final_text = "".join(text_parts)
            if request.remember:
                self.start(
                    f"memory:{run_id}",
                    self.tracked_background(run_id, "memory", self.update_memory, request),
                )
            # Durable per-conversation context notes, loaded selectively next turn.
            self.start(
                f"context:{run_id}",
                self.tracked_background(run_id, "context", self.update_context, request, final_text),
            )

    @staticmethod
    async def _watch_active(request, worker):
        """Waiting for a human does not consume the model execution budget."""
        elapsed = 0.0
        loop = asyncio.get_running_loop()
        previous = loop.time()
        while True:
            await asyncio.sleep(0.25)
            current = loop.time()
            if not request.waiting:
                elapsed += current - previous
            previous = current
            if elapsed >= request.settings.agent_timeout_seconds:
                request.stop_research = True
                if request.event_queue:
                    await request.event_queue.put(
                        {
                            "type": "status",
                            "stage": "finalizing",
                            "message": "停止扩展检索，正在整理已有证据与结论",
                        }
                    )
                return

    @asynccontextmanager
    async def active_timeout(self, request):
        task = asyncio.create_task(self._watch_active(request, asyncio.current_task()))
        try:
            yield
        except asyncio.CancelledError as exc:
            if exc.args == ("active_timeout",):
                raise TimeoutError from None
            raise
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def ask(self, run_id: str, request, values: dict) -> str:
        question, reason, options = (
            values.get("question", ""),
            values.get("reason", ""),
            values.get("options", []),
        )
        if (
            not isinstance(question, str)
            or not 1 <= len(question.strip()) <= 500
            or not isinstance(reason, str)
            or not 1 <= len(reason.strip()) <= 1000
            or not isinstance(options, list)
            or not 2 <= len(options) <= 3
            or any(not isinstance(x, str) or not 1 <= len(x.strip()) <= 200 for x in options)
            or len(set(options)) != len(options)
        ):
            raise ValueError("提问需要明确问题、必要原因，以及2–3个不同的候选项。")
        with self.sessions() as db:
            previous = db.scalars(select(Clarification).where(Clarification.run_id == run_id)).all()
            if len(previous) >= 3:
                raise ValueError("本轮已达到三次澄清上限，请根据现有信息完成可行部分并说明限制。")
            row = Clarification(
                run_id=run_id, question=question.strip(), reason=reason.strip(), options=options
            )
            db.add(row)
            db.commit()
            question_id = row.id
        future = asyncio.get_running_loop().create_future()
        self.answers[question_id] = future
        request.waiting = True
        self.set_run(run_id, "waiting")
        self.emit(
            run_id,
            {
                "type": "clarification",
                "id": question_id,
                "question": question,
                "reason": reason,
                "options": options,
            },
        )
        try:
            answer = await asyncio.wait_for(future, self.settings.clarification_timeout_seconds)
            self.emit(
                run_id, {"type": "clarification_answered", "id": question_id, "answer": answer}
            )
            self.set_run(run_id, "running")
            return answer
        finally:
            request.waiting = False
            self.answers.pop(question_id, None)
            with self.sessions() as db:
                row = db.get(Clarification, question_id)
                if row and row.status == "pending":
                    row.status = "cancelled"
                    db.commit()

    def save_artifact(self, request, event, *, run_id=None):
        content = str(event.get("content", ""))
        if len(content) > MAX_ARTIFACT_CHARS:
            raise ValueError("生成文件过大")
        name = Path(str(event.get("name", "result.txt")).replace("\\", "/")).name[:240]
        media_type = "image/svg+xml" if name.lower().endswith(".svg") else "text/plain"
        preview_url = None
        if name.lower().endswith(".html"):
            media_type = "text/html"
        if name.lower().endswith(".docx"):
            decode_docx(content)
            media_type = DOCX_MEDIA_TYPE
        if name.lower().endswith(".drawio"):
            from defusedxml import ElementTree

            preview_url = ElementTree.fromstring(content).get("data-preview-url")
            media_type = "application/vnd.jgraph.mxfile"
        if media_type == "image/svg+xml":
            from defusedxml import ElementTree

            root = ElementTree.fromstring(content)
            allowed = {
                "svg",
                "g",
                "rect",
                "text",
                "tspan",
                "line",
                "path",
                "polygon",
                "polyline",
                "circle",
                "ellipse",
                "defs",
                "marker",
                "title",
                "desc",
            }
            for node in root.iter():
                if node.tag.split("}")[-1] not in allowed:
                    raise ValueError("SVG 包含不支持的元素")
                for key, value in node.attrib.items():
                    if key.lower().startswith("on") or "href" in key.lower():
                        raise ValueError("SVG 包含不安全的属性")
                    if "url(" in value.lower() and not value.strip().startswith("url(#"):
                        raise ValueError("SVG 不允许外部资源")
        with self.sessions() as db:
            artifact = Artifact(
                user_id=request.user_id,
                conversation_id=request.conversation_id,
                name=name,
                media_type=media_type,
                content=content,
            )
            db.add(artifact)
            db.flush()
            result = {
                "type": "artifact",
                "id": artifact.id,
                "name": name,
                "media_type": media_type,
                "url": f"/api/artifacts/{artifact.id}",
                **({"preview_url": preview_url} if preview_url else {}),
            }
            if request.task and run_id:
                task = db.get(ConversationTask, request.conversation_id)
                if task and task.run_id == run_id:
                    entry = {key: result[key] for key in ("id", "name", "media_type", "url")}
                    request.task.artifacts.append(entry)
                    task.state = {**task.state, "artifacts": list(request.task.artifacts)}
            db.commit()
            return result

    async def ingest(self, document_id: str):
        try:
            async with self.ingest_semaphore:
                with self.sessions() as db:
                    doc = db.get(Document, document_id)
                    if not doc:
                        return
                    doc.status, doc.error = "processing", None
                    db.commit()
                    path, name, user_id, scope = doc.path, doc.name, doc.user_id, doc.scope
                    cached = doc.pages
                if cached:
                    pages = [Page(**page) for page in cached]
                else:
                    from research_agent.storage import FileStore

                    data = await asyncio.to_thread(FileStore(self.settings).read, Path(path))
                    pages = await asyncio.to_thread(extract_document, data, name)
                chunks = await asyncio.to_thread(chunk_pages, pages)
                with self.sessions() as db:
                    doc = db.get(Document, document_id)
                    if not doc:
                        return
                    doc.pages = [asdict(page) for page in pages]
                    doc.chunk_count = len(chunks)
                    doc.status = "indexing" if scope == "knowledge" else "ready"
                    db.commit()
                if scope == "knowledge":
                    async with asyncio.timeout(600):
                        await KnowledgeStore(self.settings).upsert(
                            user_id, document_id, name, chunks
                        )
                    with self.sessions() as db:
                        doc = db.get(Document, document_id)
                        if doc:
                            doc.status = "ready"
                            db.commit()
        except asyncio.CancelledError:
            self.fail_document(document_id, "处理已中断，请重试。")
        except ValueError as exc:
            self.fail_document(document_id, str(exc))
        except Exception:
            logger.warning("Document ingestion failed", extra={"document_id": document_id})
            self.fail_document(document_id, "文档处理失败，请检查服务配置后重试。")

    def fail_document(self, document_id, message):
        with self.sessions() as db:
            doc = db.get(Document, document_id)
            if doc:
                doc.status, doc.error = "failed", message
                db.commit()
