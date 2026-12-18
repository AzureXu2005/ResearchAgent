"""Request-scoped SDK tools for evidence, artifacts and bounded text operations."""

import asyncio
import json
import logging
import re
from itertools import zip_longest
from pathlib import PurePath
from time import monotonic
from urllib.parse import urldefrag
from uuid import uuid4
from xml.etree import ElementTree as ET

from agents import FunctionTool
from jsonschema import ValidationError, validate

from research_agent.agent.context_store import _terms
from research_agent.agent.document_reader import DocumentReader
from research_agent.agent.search_progress import source_keys
from research_agent.diagrams import DIAGRAM_SCHEMA, layout_diagram, render_drawio, render_svg
from research_agent.diagrams import render_diagram as render_diagram
from research_agent.providers.search import ProviderError, SearchProvider
from research_agent.scratch import COMMANDS, MAX_CALLS, SCRATCH_TOOLS, ScratchSpace

# 调用链：definitions 声明工具 → functions 注册到 SDK → handler 校验 → invoke 管理 → dispatch 执行。
logger = logging.getLogger(__name__)


SEARCH_TOOLS = {"search_web", "search_arxiv", "search_tavily"}
SEARCH_PREVIEW_CHARS = 1000
SEARCH_BATCH_RESULT_LIMIT = 8
SOURCE_WINDOW_CHARS = 6000
TEXT_ATTACHMENT_SUFFIXES = (".py", ".md", ".txt", ".json", ".csv", ".tex", ".html")
MAX_TEXT_ATTACHMENT_CHARS = 100_000


# 每次委派建立独立工具作用域，来源、缓存及产物仍由同一个研究任务共享。
class RunTools:
    def __init__(self, request, queue: asyncio.Queue, *, parent: "RunTools | None" = None):
        self.request = request
        self.queue = queue
        self._run = parent._run if parent else self
        if self._run is self:
            self.provider = SearchProvider(request.settings)
            self.sources: dict[str, dict] = {}
            self.source_number = 0
            self.added_sources = 0
            self.artifacts: list[dict] = []
            self.prior_artifacts = 0
            self._pages: dict[str, dict] = {}
            self.scratch = ScratchSpace(request.workspace)
            self.scratch_calls = 0
            self.delegations = 0
            self.cache = {}
            self._arxiv_lock = asyncio.Lock()
            self._arxiv_last = 0.0
        else:
            self.provider = self._run.provider
            self.sources = self._run.sources
            self.artifacts = self._run.artifacts
            self._pages = self._run._pages
            self.scratch = self._run.scratch
            self.cache = self._run.cache
        self.calls = 0
        self.search_calls = 0
        self.search_ceiling: int | None = None
        self._reserve_gaps: set[str] = set()
        self._last_search_found_new = False
        self._seen_works: set[str] = set()
        self.searches_without_progress = 0
        self.new_works = 0
        self.search_finished = False
        self.fetch_calls = 0
        self.document_reads = 0
        # Full SDK tool outputs retained only in this agent scope, for runtime
        # context compression and bounded local replay of evidence.
        self.archived_results: dict[str, str] = {}
        self.reader = DocumentReader()
        self._search_notice_sent = False

    # 合并检索/阅读结果，按 URL 或“文档ID:片段位置”去重，并分配 S1、S2 等来源编号。
    def remember(self, values: list[dict]) -> list[dict]:
        result = []
        for value in values:
            identity = value.get("url") or f"{value.get('document_id')}:{value.get('page')}"
            if identity not in self.sources and self._run.added_sources < 160:
                self._run.source_number += 1
                self._run.added_sources += 1
                self.sources[identity] = {**value, "source_id": f"S{self._run.source_number}"}
            elif identity in self.sources:
                self.sources[identity] = {**self.sources[identity], **value}
            saved = self.sources.get(identity, value)
            result.append({**saved, "text": str(value.get("text", ""))[:16000]})
        return result

    def restore_task(self, task, owned_documents: set[str] | None) -> None:
        self.sources.update({
            key: dict(value) for key, value in task.sources.items()
            if owned_documents is None or not value.get("document_id")
            or value["document_id"] in owned_documents
        })
        self.source_number = task.source_number
        for source in self.sources.values():
            self._seen_works.update(source_keys(source))
        self.artifacts.extend(task.artifacts)
        self.prior_artifacts = len(self.artifacts)

    def save_task(self) -> None:
        task = self.request.task
        if task and self.request.persist_task:
            task.source_number = self._run.source_number
            task.sources = {
                key: {
                    **value,
                    "text": str(value.get("text", ""))[:4000],
                    "checkpoint_excerpt": (
                        bool(value.get("checkpoint_excerpt")) or len(str(value.get("text", ""))) > 4000
                    ),
                }
                for key, value in self.sources.items()
            }
            self.request.persist_task(task)

    # 将账本压缩成带短摘录的 JSON，供主管或子 Agent 使用，避免反复携带全文。
    def ledger(self, excerpt_chars: int = 600, *, max_chars: int = 12000, query: str = "") -> str:
        terms = _terms(query)
        cited = set(re.findall(r"(?<![A-Za-z0-9])S[0-9]+", query))

        def priority(source):
            relevance = source.get("assessment", {}).get("relevance")
            words = _terms(str(source.get("title", "")) + " " + str(source.get("text", ""))[:1000])
            return (
                source.get("source_id") in cited, relevance != "excluded",
                sum(weight for term, weight in terms.items() if term in words),
                relevance == "direct",
            )

        entries = []
        size = 2
        for source in sorted(self.sources.values(), key=priority, reverse=True):
            entry = json.dumps(
                {**source, "text": str(source.get("text", ""))[:excerpt_chars]}, ensure_ascii=False,
            )
            if size + len(entry) + 1 <= max_chars:
                entries.append(entry)
                size += len(entry) + 1
        return "[" + ",".join(entries) + "]"

    @property
    def search_limit(self) -> int:
        caps = {"focused": 3, "standard": 6}
        scope = "focused" if self.request.general_task else self.request.search_scope
        limit = self.request.settings.agent_search_call_limit
        limit = min(limit, caps.get(scope, limit))
        return limit if self.search_ceiling is None else min(limit, self.search_ceiling)

    @property
    def fetch_limit(self) -> int:
        scope = "focused" if self.request.general_task else self.request.search_scope
        return {"focused": 5, "standard": 10, "broad": 18}.get(scope, 10)

    @property
    def search_reserve_left(self) -> int:
        if (
            self.request.general_task or self.request.stop_research or self.search_finished
            or self.search_ceiling is not None
        ):
            return 0
        reserve = self.request.settings.agent_search_reserve
        if self.request.search_scope == "focused":
            reserve = min(1, reserve)
        return max(0, reserve - len(self._reserve_gaps))

    @property
    def search_closed(self) -> str:
        if self.request.stop_research:
            return "已到任务时间边界，请根据已有证据收尾。"
        if self.search_finished:
            return "已结束候选检索。只核查仍影响结论的关键原文，随后作答。"
        broad = self.request.search_scope == "broad"
        stagnant = 3 if broad or not self.new_works else 2
        if self.searches_without_progress >= stagnant:
            return f"连续 {self.searches_without_progress} 次搜索没有新增候选，请用现有证据收尾。"
        can_extend = self._last_search_found_new or (
            broad and not self._reserve_gaps and self.searches_without_progress < 2
        )
        if self.search_calls >= self.search_limit and (not self.search_reserve_left or not can_extend):
            return f"已完成{self.search_calls}次搜索，请核查关键原文并作答。"
        return ""

    def _consume_search_budget(self, values: dict):
        if self.search_closed:
            raise ValueError(self.search_closed)
        if self.search_calls >= self.search_limit:
            gap = " ".join(values.get("evidence_gap", "").casefold().split())
            if not gap or gap in self._reserve_gaps:
                raise ValueError(
                    "备用搜索需要一个尚未核查且会改变答案的 evidence_gap。"
                )
            self._reserve_gaps.add(gap)
        self.search_calls += 1
        self._last_search_found_new = False

    def _record_search(self, payload):
        results = payload if isinstance(payload, list) else payload.get("results", [])
        added = 0
        for source in results:
            keys = source_keys(source)
            if keys and not keys.intersection(self._seen_works):
                added += 1
            self._seen_works.update(keys)
        self.new_works += added
        self.searches_without_progress = 0 if added else self.searches_without_progress + 1
        self._last_search_found_new = bool(added)

    def budget(self, turns_left: int) -> dict:
        closed = self.search_closed
        return {
            "model_turns_left": max(0, turns_left),
            "searches_left": 0 if closed else max(0, self.search_limit - self.search_calls),
            "reserve_searches_left": 0 if closed else self.search_reserve_left,
            "fetches_left": 0 if self.request.stop_research else max(0, self.fetch_limit - self.fetch_calls),
            "tool_calls_left": max(0, self.request.settings.agent_tool_call_limit - self.calls),
            "new_works": self.new_works,
            "search_status": closed,
        }

    async def _search_once(self, name: str, values: dict) -> dict | list:
        cache_args = {
            "query": " ".join(values["query"].split()),
            "count": values.get("count", 5),
        }
        if name == "search_tavily":
            cache_args["depth"] = values.get("depth", "basic")
        key = (name, json.dumps(cache_args, sort_keys=True, ensure_ascii=False))
        if key not in self.cache:
            self._consume_search_budget(values)
            payload = await self.dispatch(name, values)
            self._record_search(payload)
            self.cache[key] = self._search_previews(payload)
        return self.cache[key]

    async def _search_web_batch(self, values: dict) -> dict:
        queries = values["queries"]
        if (
            "query" in values or not isinstance(queries, list) or not 1 <= len(queries) <= 3
            or any(not isinstance(query, str) or not 1 <= len(query.strip()) <= 128 for query in queries)
        ):
            raise ValueError("queries 必须包含 1–3 条查询，每条 1–128 字符。")
        results, errors = [], []
        for query in dict.fromkeys(" ".join(query.split()) for query in queries):
            try:
                payload = await self._search_once("search_web", {
                    "query": query, "count": values.get("count", 3),
                    "evidence_gap": values.get("evidence_gap", ""),
                })
            except (ValueError, ProviderError) as exc:
                errors.append({"query": query, "reason": str(exc)})
                continue
            rows = payload if isinstance(payload, list) else payload["results"]
            batch = {"query": query, "results": rows}
            if isinstance(payload, dict) and payload.get("notice"):
                batch["notice"] = payload["notice"]
            results.append(batch)
        if not results:
            raise ValueError(errors[0]["reason"])
        ranked = zip_longest(*(batch["results"] for batch in results))
        for batch in results:
            batch["results"] = []
        seen = set()
        remaining = SEARCH_BATCH_RESULT_LIMIT
        for rank in ranked:
            for batch, row in zip(results, rank, strict=True):
                if row is None:
                    continue
                identity = row.get("source_id") or row.get("url")
                if identity in seen:
                    continue
                batch["results"].append(row)
                if identity:
                    seen.add(identity)
                remaining -= 1
                if remaining == 0:
                    return {"queries": results, "errors": errors}
        return {"queries": results, "errors": errors}

    # 统一调用边界：轨迹、预算、缓存、错误转换都在这里处理，具体业务交给 dispatch。
    async def invoke(
        self, name: str, values: dict | str, *,
        schema: dict | None = None, reader: DocumentReader | None = None,
    ) -> dict:
        # 缓存命中和失败尝试也计入工具总调用数；只有实际尝试搜索才增加搜索计数。
        self.calls += 1
        trace_id, started = str(uuid4()), monotonic()
        if schema is None:
            schema = next((spec for n, _, spec in self.definitions(True) if n == name), {})
        argument_error = ""
        raw_length = None
        if isinstance(values, str):
            # 长附件的工具参数可能被模型截断。返回可纠正的工具错误，避免中断整轮。
            raw_length = len(values)
            try:
                values = json.loads(values)
                validate(values, schema)
            except (ValueError, RecursionError):
                argument_error = (
                    "工具参数 JSON 不完整或格式错误。请重新提交完整参数；"
                    "生成长附件时可压缩冗余代码，并保留用户要求的功能。"
                )
            except ValidationError:
                argument_error = "工具参数不符合 Schema，请修正后重试。"
        if argument_error:
            trace_input = {"参数字符数": raw_length}
        elif name in SCRATCH_TOOLS:
            trace_input = {k: v for k, v in values.items() if k != "content"}
        else:
            trace_input = values
        await self.queue.put(
            {
                "type": "step_start",
                "id": trace_id,
                "kind": "tool",
                "name": name,
                "status": "running",
                "input": trace_input,
                "schema": self.json_schema(schema),
            }
        )
        await self.queue.put({"type": "status", "stage": "tool", "message": f"正在使用 {name}"})
        error = False
        try:
            if self.calls > self.request.settings.agent_tool_call_limit:
                raise ValueError("当前 Agent 工具调用已达上限，请使用已有证据完成并注明缺口。")
            if argument_error:
                raise ValueError(argument_error)
            if name == "search_web" and "queries" in values:
                payload = await self._search_web_batch(values)
            elif name in SEARCH_TOOLS:
                payload = await self._search_once(name, values)
            elif name == "fetch_page":
                cache_args = {"url": values["url"], "offset": values.get("offset", 0)}
                key = (name, json.dumps(cache_args, sort_keys=True, ensure_ascii=False))
                if key not in self.cache:
                    self.cache[key] = await self.dispatch(name, values, reader=reader)
                payload = self.cache[key]
            else:
                payload = await self.dispatch(name, values, reader=reader)
            if self.sources and (
                name in SEARCH_TOOLS or name in {"fetch_page", "search_knowledge", "read_document", "assess_source"}
            ):
                from research_agent.agent.runtime import evidence_fallback

                self.request.checkpoint = evidence_fallback(self.request, self)
                self.save_task()
        # 用户取消需向上传播，不能作为普通工具错误吞掉，否则后台任务会继续运行。
        except asyncio.CancelledError:
            await self.queue.put(
                {
                    "type": "step_end",
                    "id": trace_id,
                    "status": "cancelled",
                    "duration_ms": round((monotonic() - started) * 1000),
                    "output": "调用已取消",
                }
            )
            raise
        except (ValueError, ProviderError) as exc:
            payload, error = {"error": str(exc)}, True
        except Exception as exc:
            from research_agent.agent.runtime import AgentFailure

            if isinstance(exc, AgentFailure):
                payload = {"error": str(exc)}
            else:
                logger.warning("Tool %s failed: %s", name, type(exc).__name__)
                payload = {
                    "error": f"工具暂时不可用（{type(exc).__name__}），请使用其他来源或明确说明证据缺口。"
                }
            error = True
        await self.queue.put(
            {
                "type": "step_end",
                "id": trace_id,
                "status": "failed" if error else "completed",
                "duration_ms": round((monotonic() - started) * 1000),
                "output": {k: v for k, v in payload.items() if k != "text"}
                if name in SCRATCH_TOOLS or name == "read_tool_result" else payload,
            }
        )
        return self.result(payload, error)

    @staticmethod
    # 统一模型可见的返回结构；工具失败以 is_error 标识，让 Agent 决定换来源或说明缺口。
    def result(value, error=False) -> dict:
        return {
            "content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}],
            "is_error": error,
        }

    # 工具分发层只允许预先实现的能力，不提供任意命令执行或任意文件路径访问。
    async def dispatch(self, name: str, args: dict, *, reader: DocumentReader | None = None):
        if name in SCRATCH_TOOLS:
            if self.request.general_task or self._run.scratch_calls >= MAX_CALLS:
                raise ValueError("本轮临时处理工具不可用或已达到调用上限。")
            self._run.scratch_calls += 1
            return self.scratch.run(name, **args)
        if name == "finish_search":
            self.search_finished = True
            return {"status": "已结束候选检索", "reason": args["reason"]}
        if name == "ask_user":
            if not self.request.ask_user:
                raise ValueError("本轮不支持交互，请在最终回复中说明缺失信息。")
            answer = await self.request.ask_user(args)
            if self.request.task:
                self.request.task.add_requirement(f"补充信息（{args['question'].strip()}）：{answer}")
                self.save_task()
            return {"answer": answer}
        # 相关性判断必须关联本轮真实来源；direct 不能同时存在未满足的硬条件。
        if name == "assess_source":
            source = next(
                (s for s in self.sources.values() if s.get("source_id") == args["source_id"]), None
            )
            if source is None:
                raise ValueError("只能评估本轮实际检索或阅读的来源。")
            if args["relevance"] not in {"direct", "partial", "excluded", "uncertain"}:
                raise ValueError("无效的相关性类别。")
            if not args.get("reason", "").strip() or len(args["reason"]) > 2000:
                raise ValueError("请给出具体的相关性判断理由，最多2000字符。")
            if args["relevance"] == "direct" and (
                not args.get("matched_criteria") or args.get("unmet_criteria")
            ):
                raise ValueError("直接相关的来源必须有匹配条件且不存在未满足的硬条件。")
            source["assessment"] = {
                key: args[key]
                for key in ("relevance", "reason", "matched_criteria", "unmet_criteria")
            }
            return {"source_id": source["source_id"], **source["assessment"]}
        if name == "delegate_task":
            return await self.run_delegation(args)
        if name == "search_web":
            return self._notice_if_documents_unread(
                self.remember(await self.provider.search(args["query"], args.get("count", 5)))
            )
        if name == "search_arxiv":
            # arXiv asks clients to space requests by at least three seconds.
            async with self._run._arxiv_lock:
                now = asyncio.get_running_loop().time()
                await asyncio.sleep(max(0, 3 - (now - self._run._arxiv_last)))
                self._run._arxiv_last = asyncio.get_running_loop().time()
                results = self.remember(
                    await self.provider.arxiv(args["query"], args.get("count", 5))
                )
            if not results:
                return {
                    "results": [],
                    "notice": (
                        "arXiv 未返回匹配结果。请改用英文关键词与字段语法重试"
                        "（如 all:diffusion model molecule generation、ti:graph neural network），"
                        "中文自然语言通常检索不到；也可以改用 search_web。"
                    ),
                }
            return self._notice_if_documents_unread(results)
        if name == "search_tavily":
            return self._notice_if_documents_unread(
                self.remember(await self.provider.tavily(
                    args["query"], args.get("count", 5), depth=args.get("depth", "basic"),
                ))
            )
        if name == "read_source":
            source = next(
                (item for item in self.sources.values() if item.get("source_id") == args["source_id"]),
                None,
            )
            if source is None:
                raise ValueError("只能读取本轮已取得的来源。")
            offset = max(0, args.get("offset", 0))
            text = str(source.get("text", ""))
            end = min(len(text), offset + SOURCE_WINDOW_CHARS)
            return {
                **source, "text": text[offset:end], "offset": offset,
                "next_offset": end if end < len(text) else None,
            }
        if name == "read_tool_result":
            raw = self.archived_results.get(args["result_id"])
            if raw is None:
                raise ValueError("该结果编号不属于当前 Agent 或不存在。")
            offset = max(0, args.get("offset", 0))
            end = min(len(raw), offset + SOURCE_WINDOW_CHARS)
            return {
                "result_id": args["result_id"], "text": raw[offset:end], "offset": offset,
                "total_characters": len(raw),
                "next_offset": end if end < len(raw) else None,
            }
        # offset 是字符偏移量：每次只返回一个窗口，并告知是否还有后续正文。
        if name == "fetch_page":
            url = urldefrag(args["url"])[0]
            if url not in self._pages:
                if self.request.stop_research or self.fetch_calls >= self.fetch_limit:
                    raise ValueError("原文访问额度已用完。可继续阅读已取得的原文，或据现有证据作答。")
                self.fetch_calls += 1
                self._pages[url] = await self.provider.fetch(url)
            value = self._pages[url].copy()
            offset = max(0, args.get("offset", 0))
            text = value["text"]
            value["text"] = text[offset : offset + 16000]
            result = self.remember([value])[0]
            return {
                **result,
                "offset": offset,
                "total_characters": len(text),
                "has_more": offset + 16000 < len(text),
            }
        # 私有知识库的用户范围由注入的回调保证；本轮附件则在下方再次检查授权目录。
        if name == "search_knowledge":
            return self.remember(await self.request.knowledge_search(args["query"]))
        if name == "list_documents":
            return [
                {"id": d["id"], "name": d["name"], "characters": len(d["text"])}
                for d in self.request.documents
            ]
        # 按文档 ID 找本轮授权附件，可用 find 定位、offset 续读，并把片段加入来源账本。
        if name == "read_document":
            document = next(
                (d for d in self.request.documents if d["id"] == args["document_id"]), None
            )
            if document is None:
                raise ValueError("文档不在本轮授权附件中。")
            reader = reader or self.reader
            documents = self.request.documents
            result = (
                {"document_id": document["id"], "name": document["name"]}
                if reader.closed(documents)
                else reader.read(document, args, self.request.settings.read_window_chars)
            )
            if "text" in result:
                self.document_reads += 1
                source, = self.remember([{
                    "document_id": document["id"],
                    "title": document["name"],
                    "text": result["text"],
                    "page": f"offset:{result['offset']}",
                }])
                if "source_id" in source:
                    result["source_id"] = source["source_id"]
            if reason := reader.closure_reason(documents):
                result.update({
                    "reading_closed": True,
                    "reason": reason,
                    "unread_content": reason != "all_read",
                    "next_offset": None,
                    "has_more": False,
                    "notice": "附件读取已结束，请根据已读证据完成分析，并说明仍未核实的内容。",
                })
            return result
        # 只读取本轮允许的技能及其资源；读取脚本文本不等于执行脚本。
        if name == "read_skill":
            skill = next((s for s in self.request.skills if s["name"] == args["name"]), None)
            if skill is None:
                raise ValueError("技能不在本轮授权列表中。")
            from research_agent.skills import read_skill_resource

            return read_skill_resource(skill, args.get("path", "SKILL.md"), args.get("offset", 0))
        # 当前实现先交付 SVG；配置 draw.io MCP 时额外生成可编辑文件，后者失败不影响 SVG。
        if name == "create_diagram":
            # The SVG artifact is always delivered; the editable draw.io file is an
            # optional enhancement and its failure must not block the diagram.
            try:
                diagram = layout_diagram(
                    args["title"], args["nodes"], args.get("edges", []), args.get("description", "")
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(str(exc)) from None
            name = args.get("name", "model-diagram.svg")
            if not name.endswith(".svg") or len(name) > 100 or "/" in name or "\\" in name:
                raise ValueError("图文件名必须是不含路径的 .svg 名称。")
            result = {"svg": await self.artifact(name, "image/svg+xml", render_svg(diagram))}
            if self.request.settings.drawio_mcp_entry:
                from research_agent.drawio import DrawioError, create_drawio

                try:
                    drawio = await create_drawio(self.request.settings, args, diagram=diagram)
                except Exception as exc:
                    reason = str(exc) if isinstance(exc, DrawioError) else type(exc).__name__
                    logger.warning("draw.io preview unavailable: %s", reason)
                    result["drawio_note"] = f"在线预览暂不可用。可下载并打开 .drawio 文件。{reason}"
                    drawio = ET.tostring(render_drawio(diagram), encoding="unicode")
                filename = PurePath(name).stem + ".drawio"
                result["drawio"] = await self.artifact(
                    filename, "application/vnd.jgraph.mxfile", drawio
                )
            return result
        # 产物只允许白名单文本后缀和不含路径的文件名；这里不执行生成的代码。
        if name == "create_file":
            filename, content = args["name"], args["content"]
            extension = PurePath(filename).suffix.lower()
            if (
                not filename
                or len(filename) > 100
                or any(char in filename for char in '/\\:*?"<>|')
                or any(ord(char) < 32 for char in filename)
            ):
                raise ValueError("附件名须为 1–100 字符的文件名，不可包含路径或非法字符。")
            if extension not in TEXT_ATTACHMENT_SUFFIXES:
                supported = "、".join(TEXT_ATTACHMENT_SUFFIXES)
                raise ValueError(f"create_file 支持的后缀：{supported}。SVG 和 draw.io 请用 create_diagram。")
            if len(content) > MAX_TEXT_ATTACHMENT_CHARS:
                raise ValueError(f"文本附件内容最多 {MAX_TEXT_ATTACHMENT_CHARS} 字符。")
            if extension == ".py" and (
                len(content.encode("utf-8")) > 16 * 1024
                or sum(
                    a["name"].lower().endswith(".py")
                    for a in self.artifacts[self._run.prior_artifacts:]
                ) >= 2
            ):
                raise ValueError("每轮最多交付两个 16 KiB 内的 Python 示例。")
            media_type = "text/html" if extension == ".html" else "text/plain"
            return await self.artifact(filename, media_type, content)
        raise ValueError("未知工具。")

    # 若尚未读附件却开始联网，只提醒一次；这是提示而非禁止搜索。
    def _notice_if_documents_unread(self, payload):
        """Once per run, remind the agent that attached documents may already answer
        the question before it spends search budget."""
        if self.request.documents and self.document_reads == 0 and not self._search_notice_sent:
            self._search_notice_sent = True
            return {
                "notice": (
                    "本轮已附带文档且尚未读取正文。若问题可由附件回答，请先用 "
                    "read_document 阅读附件（list_documents 查看编号），不要重复联网搜索；"
                    "只有确实需要外部信息（如发表状态、与其他工作比较）时才继续搜索。"
                ),
                "results": payload,
            }
        return payload

    @staticmethod
    def _search_previews(payload):
        rows = payload if isinstance(payload, list) else payload.get("results", [])
        previews = [
            {**row, "text": row["text"][:SEARCH_PREVIEW_CHARS], "next_offset": SEARCH_PREVIEW_CHARS}
            if len(row.get("text", "")) > SEARCH_PREVIEW_CHARS else row
            for row in rows
        ]
        return previews if isinstance(payload, list) else {**payload, "results": previews}

    # 委派的是有预算和权限限制的独立角色调用，结果回到主管，不直接作为最终回答发布。
    async def run_delegation(self, args: dict) -> dict:
        from research_agent.agent import prompts
        from research_agent.agent.runtime import AgentFailure, call_role, role_name

        task_type = args.get("task_type")
        task = str(args.get("task", "")).strip()
        # Read-only specialists cannot delegate, ask the user, or create artifacts.
        read_only_deny = {"delegate_task", "ask_user"}
        reviewer_deny = read_only_deny | {
            "assess_source",
            "search_web",
            "search_arxiv",
            "search_tavily",
            "fetch_page",
            "search_knowledge",
            "read_skill",
        }
        synthesizer_deny = read_only_deny | {
            "assess_source",
            "search_web",
            "search_arxiv",
            "search_tavily",
            "fetch_page",
            "search_knowledge",
            "list_documents",
            "read_document",
            "read_skill",
        }
        # 元组依次指定提示词、最多模型轮次、禁用工具集合、是否可创建产物。
        mapping = {
            "investigate": (prompts.INVESTIGATOR, 10, read_only_deny, False),
            "review": (prompts.REVIEWER, 3, reviewer_deny, False),
            "deep_analysis": (prompts.DEEP_ANALYSIS, 12, read_only_deny, False),
            "synthesize": (prompts.SYNTHESIZER, 3, synthesizer_deny, True),
        }
        if task_type not in mapping:
            raise ValueError("task_type 必须是 investigate、review、deep_analysis 或 synthesize。")
        if not 1 <= len(task) <= 4000:
            raise ValueError("委派任务描述需为 1–4000 字符，请写明目标、范围与要求。")
        scope = ""
        if task_type == "review":
            claims = args.get("review_claims")
            if not isinstance(claims, list) or not 1 <= len(claims) <= 3 or any(
                not isinstance(row, dict) or any(
                    not isinstance(row.get(key), str) or not 1 <= len(row[key].strip()) <= 600
                    for key in ("claim", "impact")
                )
                for row in claims
            ):
                raise ValueError("复核需要 1–3 条具体断言，并逐条说明复核结果会改变什么结论。")
            scope = "\n仅复核以下影响结论的疑点：" + json.dumps(claims, ensure_ascii=False)
        if task_type == "synthesize":
            deliverable = args.get("deliverable")
            if (
                not isinstance(deliverable, dict)
                or any(not isinstance(deliverable.get(key), str) or not deliverable[key].strip()
                       for key in ("name", "purpose"))
                or len(deliverable["name"]) > 100 or len(deliverable["purpose"]) > 600
                or PurePath(deliverable["name"]).suffix.lower()
                not in TEXT_ATTACHMENT_SUFFIXES + (".svg", ".drawio")
            ):
                raise ValueError("整理需要明确独立产物的文件名和用途。")
            scope = "\n单独交付以下产物：" + json.dumps(deliverable, ensure_ascii=False)
        if self.request.stop_research:
            raise ValueError("已到任务时间边界，请根据已有证据收尾。")
        if self._run.delegations >= self.request.settings.agent_delegation_limit:
            raise ValueError("本轮委派次数已达上限，请自行完成剩余工作。")
        self._run.delegations += 1
        role_prompt, max_turns, deny, allow_artifacts = mapping[task_type]
        # 子角色接收明确子任务与来源账本；不直接继承主管全部 SDK 消息历史。
        content = (
            "被委派的子任务：\n"
            + task
            + scope
            + "\n\n当前已取得的证据（来源账本节选，供参考；可在需要时重新调用工具核实）：\n"
            + self.ledger(450, max_chars=8000, query=task)
        )
        if self.request.task:
            content += "\n当前研究目标及用户要求：\n" + json.dumps(
                self.request.task.context(), ensure_ascii=False,
            )
        tools = RunTools(self.request, self.queue, parent=self)
        artifact_count = len(self.artifacts)
        try:
            output = await call_role(
                self.request,
                role_prompt,
                content,
                max_turns,
                tools,
                allow_artifacts=allow_artifacts,
                deny=deny or frozenset(),
            )
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            logger.warning(
                "Delegation %s failed: %s", task_type, type(exc).__name__, exc_info=False
            )
            raise AgentFailure(
                f"{role_name(role_prompt)}子智能体执行失败（{type(exc).__name__}），"
                "请自行完成该子任务，或调整任务描述后重新委托。"
            ) from None
        if not output or not output.strip():
            raise ValueError(
                f"{role_name(role_prompt)}子智能体没有返回有效内容，"
                "请在任务描述中补充具体要求后重试。"
            )
        if task_type == "synthesize" and not any(
            item["name"] == deliverable["name"] for item in self.artifacts[artifact_count:]
        ):
            raise ValueError("整理子智能体尚未生成指定产物。请调整委派或继续已有工作。")
        return {"task_type": task_type, "output": output[:16000]}

    # 发出产物事件并返回引用信息；实际持久化由消费队列事件的外层任务管理器负责。
    async def artifact(self, name: str, media_type: str, content: str) -> dict:
        if len(self.artifacts) - self._run.prior_artifacts >= 12:
            raise ValueError("本轮附件数量已达上限。")
        artifact = {
            "type": "artifact",
            "id": str(uuid4()),
            "name": name,
            "media_type": media_type,
            "content": content,
        }
        self.artifacts.append(artifact)
        await self.queue.put(artifact)
        return {"artifact_id": artifact["id"], "name": name, "status": "created"}

    # 声明模型可见的工具名、用途和参数 Schema；增加工具时也需在 dispatch 实现执行逻辑。
    def definitions(self, allow_artifacts: bool = True):
        definitions = [
            (
                "finish_search",
                "当当前步骤的关键问题已覆盖时，结束该步骤的候选检索。仍可读取原文和附件。",
                {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string", "minLength": 1, "maxLength": 240,
                            "description": "说明已覆盖哪些核心问题，或剩余证据为何不足以继续搜索。",
                        },
                    },
                    "required": ["reason"],
                },
            ),
            (
                "ask_user",
                "仅当关键信息缺失导致无法继续或实质歧义不可自行消解时提问；2–3候选+自由输入。",
                {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "reason": {"type": "string"},
                        "options": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 3,
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["question", "reason", "options"],
                },
            ),
            (
                "assess_source",
                "按用户硬条件评估候选来源，记录直接相关/部分相关/排除/待核实及证据理由。",
                {
                    "type": "object",
                    "properties": {
                        "source_id": {"type": "string"},
                        "relevance": {
                            "type": "string",
                            "enum": ["direct", "partial", "excluded", "uncertain"],
                        },
                        "reason": {"type": "string"},
                        "matched_criteria": {"type": "array", "items": {"type": "string"}},
                        "unmet_criteria": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": [
                        "source_id",
                        "relevance",
                        "reason",
                        "matched_criteria",
                        "unmet_criteria",
                    ],
                },
            ),
            (
                "search_web",
                "搜索公开网页。用 query 提交一条，或用 queries 提交最多三条互补查询，每条独立计额。"
                "先看候选摘要，必要时用 read_source 阅读缓存正文。",
                {"query": str},
            ),
            (
                "search_arxiv",
                "arXiv 元数据与摘要搜索；必须用英文关键词与字段语法（all:、ti:、au: 加 AND/OR），中文自然语言通常查不到。",
                {"query": str},
            ),
            (
                "read_source",
                "按账本中的 source_id（如 S1）读取已取得的正文片段。附件的 document_id 请用 read_document。",
                {
                    "type": "object",
                    "properties": {
                        "source_id": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0},
                    },
                    "required": ["source_id"],
                },
            ),
            (
                "read_tool_result",
                "回读运行时上下文压缩保留的本 Agent 原始工具返回。只接受压缩结果给出的 result_id，"
                "按 offset 分段读取；不重新执行原工具，不消耗搜索额度。",
                {
                    "type": "object",
                    "properties": {
                        "result_id": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0},
                    },
                    "required": ["result_id"],
                },
            ),
            (
                "fetch_page",
                "读取公开网页全文，每次16000字符，可用offset续读。",
                {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0},
                    },
                    "required": ["url"],
                },
            ),
            ("search_knowledge", "检索当前用户的私有知识库，返回引用页码。", {"query": str}),
            ("list_documents", "列出本轮用户附件及字符长度。", {}),
            (
                "read_document",
                "按本轮问题读取附件。用 find 定位关键章节，只在仍需上下文时用返回的 next_offset 续读。"
                "has_more 表示后面还有正文；读到足够证据即可回答。引用数字时读齐相关表头和指标口径。",
                {
                    "type": "object",
                    "properties": {
                        "document_id": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0},
                        "find": {"type": "string"},
                    },
                    "required": ["document_id"],
                },
            ),
            (
                "delegate_task",
                "把明确子任务交给专职子智能体并返回结果：investigate=文献搜寻与证据检索；review=独立复核（可读附件原文核对，不检索）；deep_analysis=研读论文与方法论述（可读附件、按需检索）；synthesize=整理资料成最终回答（只能生成附件）。",
                {
                    "type": "object",
                    "properties": {
                        "task_type": {
                            "type": "string",
                            "enum": ["investigate", "review", "deep_analysis", "synthesize"],
                        },
                        "task": {"type": "string"},
                        "review_claims": {
                            "type": "array", "minItems": 1, "maxItems": 3,
                            "description": "仅 review 使用。列出会影响结论的具体断言和判断影响。",
                            "items": {
                                "type": "object", "required": ["claim", "impact"],
                                "properties": {"claim": {"type": "string"}, "impact": {"type": "string"}},
                            },
                        },
                        "deliverable": {
                            "type": "object", "required": ["name", "purpose"],
                            "description": "仅 synthesize 使用。指定独立产物的文件名和用途。",
                            "properties": {"name": {"type": "string"}, "purpose": {"type": "string"}},
                        },
                    },
                    "required": ["task_type", "task"],
                },
            ),
            (
                "read_skill",
                "按需启用技能：先读入口和目录，再按path读取相关文件；offset用于长文续读。脚本仅可阅读。",
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "path": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0},
                    },
                    "required": ["name"],
                },
            ),
        ]
        if self.request.settings.tavily_api_key:
            definitions.append((
                "search_tavily",
                "交叉检索公开资料。默认 basic，仅在结果不足以填补关键缺口时用 advanced。",
                {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "depth": {"type": "string", "enum": ["basic", "advanced"]},
                    },
                    "required": ["query"],
                },
            ))
        if not self.request.general_task:
            file_name = {"type": "string", "description": "会话临时文本文件名，如 papers.tsv。"}
            definitions.extend([
                (
                    "read_file",
                    "读取本会话临时文件的一个字符窗口。读取论文请用 read_document。",
                    {
                        "type": "object",
                        "properties": {
                            "name": file_name,
                            "offset": {"type": "integer", "minimum": 0},
                        },
                        "required": ["name"],
                    },
                ),
                (
                    "write_file",
                    "写入或覆盖会话临时文本，用于整理题录、数据和摘录。单文件最多 64 KiB。",
                    {
                        "type": "object",
                        "properties": {
                            "name": file_name,
                            "content": {"type": "string", "maxLength": 65536},
                        },
                        "required": ["name", "content"],
                    },
                ),
                (
                    "bash",
                    "对会话临时文本执行白名单命令：列文件、筛选、排序、去重或统计。",
                    {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string", "enum": list(COMMANDS),
                                "description": "填写单个命令名；无脚本、管道、重定向或执行系统命令。",
                            },
                            "name": {**file_name, "description": "输入文件名；ls 无需填写。"},
                            "query": {
                                "type": "string", "maxLength": 200,
                                "description": "grep 的字面查找词，不区分大小写，不解析正则。",
                            },
                            "limit": {
                                "type": "integer", "minimum": 1, "maximum": 100,
                                "description": "返回行数，默认 20；ls 和 wc 不使用。",
                            },
                            "output": {
                                "type": "string",
                                "description": "可选临时输出文件名。保存排序、去重和筛选的完整结果，"
                                "或 head/tail 所选行。ls 和 wc 不使用。",
                            },
                        },
                        "required": ["command"],
                    },
                ),
            ])
        if allow_artifacts:
            definitions.extend(
                [
                    (
                        "create_diagram",
                        "生成模型架构图：始终交付SVG附件；配置了draw.io MCP时额外交付可编辑.drawio。stage为阶段列，lane为分支行；默认绘制 5–9 个核心节点，同阶段公用同一 group，type 区分输入、处理、融合、损失和输出。把公式、指标和细碎步骤留在正文；只给有助理解的边标注。训练反馈用dashed。禁止在回答正文粘贴SVG源码。",
                        DIAGRAM_SCHEMA,
                    ),
                    (
                        "create_file",
                        "生成可下载的 HTML、Markdown、纯文本、LaTeX、JSON、CSV 或小型 Python 示例。"
                        "HTML 请提供完整页面并使用 UTF-8 编码声明。SVG 和 draw.io 请用 create_diagram。",
                        {"name": str, "content": str},
                    ),
                ]
            )
        for index, (name, description, schema) in enumerate(definitions):
            if name in SEARCH_TOOLS:
                schema = {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "与当前问题直接相关的搜索式；arXiv支持字段语法。",
                            "minLength": 1,
                            "maxLength": 128 if name == "search_web" else 400,
                        },
                        "evidence_gap": {
                            "type": "string",
                            "maxLength": 240,
                            "description": "说明本次查询要补哪个具体证据缺口。使用备用次数时必填，且不得重复。",
                        },
                        "count": {
                            "type": "integer",
                            "description": "本次最多返回的候选条数，默认5，建议3–5；不是搜索轮数。",
                            "default": 5,
                            "minimum": 1,
                            "maximum": 10,
                        },
                    },
                    "required": ["query"],
                }
                if name == "search_web":
                    schema.pop("required")
                    schema["oneOf"] = [{"required": ["query"]}, {"required": ["queries"]}]
                    schema["properties"]["queries"] = {
                        "type": "array", "minItems": 1, "maxItems": 3,
                        "items": {"type": "string", "minLength": 1, "maxLength": 128},
                        "description": "一组互补搜索式，批量时每条默认返回3个候选。",
                    }
                if name == "search_tavily":
                    schema["properties"]["depth"] = {
                        "type": "string", "enum": ["basic", "advanced"],
                        "description": "默认 basic；关键缺口仍未覆盖时可用 advanced。",
                    }
            definitions[index] = (name, description, self.json_schema(schema))
        return definitions

    @staticmethod
    # 将简写参数转换为 JSON Schema，递归补充说明并禁止未声明字段；深拷贝避免修改原定义。
    def json_schema(schema: dict) -> dict:
        from copy import deepcopy

        descriptions = {
            "query": "搜索关键词或需要知识库回答的问题。",
            "question": "需要用户回答的一个关键问题。",
            "reason": "必须澄清或作出此评估的具体依据。",
            "options": "2–3个互斥候选答案，用户也可自由输入。",
            "source_id": "本轮工具返回的来源编号，例如S1。",
            "relevance": "direct完全匹配；partial部分匹配；excluded无关；uncertain待核实。",
            "matched_criteria": "已满足的用户条件及证据。",
            "unmet_criteria": "尚未满足或未核实的用户条件。",
            "url": "要读取的公开HTTP(S)网页或PDF地址。",
            "offset": "从0开始的字符偏移量，用于继续读取，不是页码。",
            "document_id": "list_documents或本轮附件目录返回的文档ID。",
            "find": "在文档中定位的关键词；省略则按offset读取。",
            "name": "技能目录中的名称；创建附件时为带后缀的文件名。",
            "path": "技能目录列出的相对路径，默认SKILL.md。",
            "task_type": "要委派的子智能体类型：investigate、review、deep_analysis 或 synthesize。",
            "task": "委派给子智能体的完整任务描述，写明目标、范围与要求。",
            "content": "要保存的完整UTF-8文本；不会执行其中代码。",
            "title": "图的标题。",
            "description": "图的用途、关键路径及证据说明。",
            "nodes": "图中节点，每项定义一个操作或数据。",
            "edges": "有向连接，端点必须引用已有节点ID。",
            "id": "节点的唯一标识，供边引用。",
            "label": "显示的节点名称或边传递的数据。",
            "detail": "节点执行的具体操作。",
            "stage": "从左向右的阶段列号，0开始。",
            "lane": "从上向下的并行分支行号，0开始；节点不能占相同网格。",
            "group": "模块分组，如训练、推理或预处理。",
            "type": "节点形状或类型。",
            "source": "边起点的节点ID。",
            "target": "边终点的节点ID。",
            "style": "solid实线为数据流，dashed虚线为训练约束或反馈。",
        }
        result = (
            deepcopy(schema)
            if schema.get("type") == "object"
            else {
                "type": "object",
                "properties": {key: {"type": "string"} for key in schema},
                "required": list(schema),
            }
        )

        def describe(node):
            if node.get("type") == "object":
                node["additionalProperties"] = False
            for key, value in node.get("properties", {}).items():
                value.setdefault("description", descriptions.get(key, key))
                describe(value)
            if isinstance(node.get("items"), dict):
                describe(node["items"])

        describe(result)
        return result

    # 将声明转换为 SDK FunctionTool；这里的 handler 是模型调用工具时真正执行的回调。
    def functions(
        self, allow_artifacts: bool = True, *, max_turns: int | None = None,
        reader: DocumentReader | None = None,
    ) -> list[FunctionTool]:
        registered = []
        focused_reading = self.request.search_scope == "focused" and not self.request.read_full_documents
        reader = reader or DocumentReader(max_windows=6 if focused_reading else None)

        def search_enabled(context, agent):
            return not self.search_closed

        def delegation_enabled(context, agent):
            return (
                not self.request.stop_research
                and self._run.delegations < self.request.settings.agent_delegation_limit
            )

        def read_enabled(context, agent):
            return bool(self.request.documents)

        for name, description, schema in self.definitions(allow_artifacts):
            # 参数解析与校验统一进入工具轨迹，失败结果可由模型在下一轮修正。
            async def handler(context, arguments: str, tool_name=name, spec=schema):
                result = await self.invoke(tool_name, arguments, schema=spec, reader=reader)
                if max_turns is not None and context is not None:
                    result["budget"] = self.budget(max_turns - context.usage.requests)
                return json.dumps(result, ensure_ascii=False)

            registered.append(
                FunctionTool(
                    name=name,
                    description=description,
                    params_json_schema=self.json_schema(schema),
                    on_invoke_tool=handler,
                    strict_json_schema=False,
                    is_enabled=(
                        search_enabled if name in SEARCH_TOOLS or name == "finish_search"
                        else delegation_enabled if name == "delegate_task"
                        else read_enabled if name == "read_document"
                        else True
                    ),
                )
            )
        return registered
