"""Request-scoped SDK tools. Content is data; no shell or arbitrary filesystem access."""

import asyncio
import json
from pathlib import PurePath
from time import monotonic
from uuid import uuid4

from agents import FunctionTool

from research_agent.diagrams import DIAGRAM_SCHEMA, render_diagram
from research_agent.providers.search import ProviderError, SearchProvider


class RunTools:
    def __init__(self, request, queue: asyncio.Queue):
        self.request = request
        self.queue = queue
        self.provider = SearchProvider(request.settings)
        self.sources: dict[str, dict] = {}
        self.artifacts: list[dict] = []
        self.calls = 0
        self._arxiv_lock = asyncio.Lock()
        self._arxiv_last = 0.0

    def remember(self, values: list[dict]) -> list[dict]:
        result = []
        for value in values:
            identity = value.get("url") or f"{value.get('document_id')}:{value.get('page')}"
            if identity not in self.sources and len(self.sources) < 160:
                self.sources[identity] = {**value, "source_id": f"S{len(self.sources) + 1}"}
            elif identity in self.sources:
                self.sources[identity] = {**self.sources[identity], **value}
            saved = self.sources.get(identity, value)
            result.append({**saved, "text": str(value.get("text", ""))[:16000]})
        return result

    def ledger(self, excerpt_chars: int = 600) -> str:
        return json.dumps(
            [{**v, "text": str(v.get("text", ""))[:excerpt_chars]} for v in self.sources.values()],
            ensure_ascii=False,
        )

    async def invoke(self, name: str, values: dict) -> dict:
        self.calls += 1
        trace_id, started = str(uuid4()), monotonic()
        schemas = {n: schema for n, _, schema in self.definitions(True)}
        await self.queue.put(
            {
                "type": "step_start",
                "id": trace_id,
                "kind": "tool",
                "name": name,
                "status": "running",
                "input": values,
                "schema": self.json_schema(schemas.get(name, {})),
            }
        )
        await self.queue.put({"type": "status", "stage": "tool", "message": f"正在使用 {name}"})
        error = False
        try:
            if self.calls > 90:
                raise ValueError("本轮工具调用已达上限，请使用已有证据完成并注明缺口。")
            payload = await self.dispatch(name, values)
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
        except Exception:
            payload, error = {"error": "工具暂时不可用，请使用其他来源或明确说明证据缺口。"}, True
        await self.queue.put(
            {
                "type": "step_end",
                "id": trace_id,
                "status": "failed" if error else "completed",
                "duration_ms": round((monotonic() - started) * 1000),
                "output": payload,
            }
        )
        return self.result(payload, error)

    @staticmethod
    def result(value, error=False) -> dict:
        return {
            "content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}],
            "is_error": error,
        }

    async def dispatch(self, name: str, args: dict):
        if name == "ask_user":
            if not self.request.ask_user:
                raise ValueError("本轮不支持交互，请在最终回复中说明缺失信息。")
            return {"answer": await self.request.ask_user(args)}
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
        if name == "search_web":
            return self.remember(await self.provider.search(args["query"], args.get("count", 8)))
        if name == "search_arxiv":
            # arXiv asks clients to space requests by at least three seconds.
            async with self._arxiv_lock:
                now = asyncio.get_running_loop().time()
                await asyncio.sleep(max(0, 3 - (now - self._arxiv_last)))
                self._arxiv_last = asyncio.get_running_loop().time()
                return self.remember(await self.provider.arxiv(args["query"], args.get("count", 8)))
        if name == "search_tavily":
            return self.remember(await self.provider.tavily(args["query"], args.get("count", 8)))
        if name == "fetch_page":
            value = await self.provider.fetch(args["url"])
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
        if name == "search_knowledge":
            return self.remember(await self.request.knowledge_search(args["query"]))
        if name == "list_documents":
            return [
                {"id": d["id"], "name": d["name"], "characters": len(d["text"])}
                for d in self.request.documents
            ]
        if name == "read_document":
            document = next(
                (d for d in self.request.documents if d["id"] == args["document_id"]), None
            )
            if document is None:
                raise ValueError("文档不在本轮授权附件中。")
            text = document["text"]
            offset = max(0, args.get("offset", 0))
            if args.get("find"):
                found = text.casefold().find(args["find"].casefold(), offset)
                if found == -1:
                    return {"found": False, "total_characters": len(text)}
                offset = max(0, found - 1000)
            excerpt = text[offset : offset + 18000]
            self.remember(
                [
                    {
                        "document_id": document["id"],
                        "title": document["name"],
                        "text": excerpt,
                        "page": f"offset:{offset}",
                    }
                ]
            )
            return {
                "document_id": document["id"],
                "name": document["name"],
                "text": excerpt,
                "offset": offset,
                "total_characters": len(text),
                "has_more": offset + 18000 < len(text),
            }
        if name == "read_skill":
            skill = next((s for s in self.request.skills if s["name"] == args["name"]), None)
            if skill is None:
                raise ValueError("技能不在本轮授权列表中。")
            from research_agent.skills import read_skill_resource

            return read_skill_resource(skill, args.get("path", "SKILL.md"), args.get("offset", 0))
        if name == "create_diagram":
            if self.request.settings.drawio_mcp_entry:
                from research_agent.drawio import create_drawio

                content = await create_drawio(self.request.settings, args)
                filename = PurePath(args.get("name", "model-diagram.svg")).stem + ".drawio"
                return await self.artifact(filename, "application/vnd.jgraph.mxfile", content)
            content = render_diagram(
                args["title"], args["nodes"], args.get("edges", []), args.get("description", "")
            )
            name = args.get("name", "model-diagram.svg")
            if not name.endswith(".svg") or len(name) > 100 or "/" in name or "\\" in name:
                raise ValueError("图文件名必须是不含路径的 .svg 名称。")
            return await self.artifact(name, "image/svg+xml", content)
        if name == "create_file":
            filename, content = args["name"], args["content"]
            if (
                not filename
                or len(filename) > 100
                or "/" in filename
                or "\\" in filename
                or PurePath(filename).suffix.lower()
                not in {".py", ".md", ".txt", ".json", ".csv", ".tex"}
                or len(content) > 100000
            ):
                raise ValueError("只能生成有安全文件名的文本附件，内容不能超过 100000 字符。")
            return await self.artifact(filename, "text/plain", content)
        raise ValueError("未知工具。")

    async def artifact(self, name: str, media_type: str, content: str) -> dict:
        if len(self.artifacts) >= 12:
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

    def definitions(self, allow_artifacts: bool = True):
        definitions = [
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
            ("search_web", "DeepSeek 多角度网络检索，单个搜索式最多128字符。", {"query": str}),
            (
                "search_arxiv",
                "arXiv 元数据与摘要搜索；使用 all:、ti:、au: 和 AND/OR 语法。",
                {"query": str},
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
                "读取本轮附件中的文本与页码标记。offset续读或find定位关键词。",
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
            definitions.append(("search_tavily", "使用 Tavily 交叉检索公开资料。", {"query": str}))
        if allow_artifacts:
            definitions.extend(
                [
                    (
                        "create_diagram",
                        "生成结构化SVG：stage为从左到右阶段、lane为上下分支；边必须标注数据/依赖；训练反馈用dashed。",
                        DIAGRAM_SCHEMA,
                    ),
                    (
                        "create_file",
                        "生成可下载的代码/Markdown/LaTeX/JSON/CSV文本附件；不会执行代码。",
                        {"name": str, "content": str},
                    ),
                ]
            )
        return definitions

    @staticmethod
    def json_schema(schema: dict) -> dict:
        if schema.get("type") == "object":
            return {**schema, "additionalProperties": False}
        return {
            "type": "object",
            "properties": {key: {"type": "string"} for key in schema},
            "required": list(schema),
            "additionalProperties": False,
        }

    def functions(self, allow_artifacts: bool = True) -> list[FunctionTool]:
        registered = []
        for name, description, schema in self.definitions(allow_artifacts):

            async def handler(context, arguments: str, tool_name=name):
                values = json.loads(arguments)
                # Validate optional/non-strict JSON schemas before tool dispatch.
                from jsonschema import ValidationError, validate

                spec = next(s for n, _, s in self.definitions(allow_artifacts) if n == tool_name)
                try:
                    validate(values, self.json_schema(spec))
                except ValidationError:
                    return json.dumps({"error": "工具参数不符合 Schema，请修正后重试。"})
                return json.dumps(await self.invoke(tool_name, values), ensure_ascii=False)

            registered.append(
                FunctionTool(
                    name=name,
                    description=description,
                    params_json_schema=self.json_schema(schema),
                    on_invoke_tool=handler,
                    strict_json_schema=False,
                )
            )
        return registered
