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
        self.search_calls = 0
        self.cache = {}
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
            network = name in {"search_web", "search_arxiv", "search_tavily", "fetch_page"}
            key = (name, json.dumps(values, sort_keys=True, ensure_ascii=False))
            if key in self.cache:
                payload = self.cache[key]
            else:
                if network and self.request.stop_research:
                    raise ValueError(
                        "检索已结束。不要再调用检索工具，请立即依据已有证据回答本轮问题并标明缺口。"
                    )
                if name.startswith("search_") and name != "search_knowledge":
                    self.search_calls += 1
                    if self.search_calls > 6:
                        self.request.stop_research = True
                        raise ValueError("已完成6次搜索，请停止扩展，按已有证据回答。")
                payload = await self.dispatch(name, values)
                if network:
                    self.cache[key] = payload
                if self.sources:
                    from research_agent.agent.runtime import evidence_fallback

                    self.request.checkpoint = evidence_fallback(self.request, self)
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
            return self.remember(await self.provider.search(args["query"], args.get("count", 5)))
        if name == "search_arxiv":
            # arXiv asks clients to space requests by at least three seconds.
            async with self._arxiv_lock:
                now = asyncio.get_running_loop().time()
                await asyncio.sleep(max(0, 3 - (now - self._arxiv_last)))
                self._arxiv_last = asyncio.get_running_loop().time()
                return self.remember(await self.provider.arxiv(args["query"], args.get("count", 5)))
        if name == "search_tavily":
            return self.remember(await self.provider.tavily(args["query"], args.get("count", 5)))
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
                        "通过配置的 draw.io MCP 创建可编辑图；未配置时生成SVG。stage为阶段列，lane为分支行；边标注数据，训练反馈用dashed。",
                        DIAGRAM_SCHEMA,
                    ),
                    (
                        "create_file",
                        "生成可下载的代码/Markdown/LaTeX/JSON/CSV文本附件；不会执行代码。",
                        {"name": str, "content": str},
                    ),
                ]
            )
        for index, (name, description, schema) in enumerate(definitions):
            if name in {"search_web", "search_arxiv", "search_tavily"}:
                schema = {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "与当前问题直接相关的搜索式；arXiv支持字段语法。",
                            "minLength": 1,
                            "maxLength": 128 if name == "search_web" else 400,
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
            definitions[index] = (name, description, self.json_schema(schema))
        return definitions

    @staticmethod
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
