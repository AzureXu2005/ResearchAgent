"""Explicit skill selection and artifact checks around the research roles."""

import json

from jsonschema import ValidationError, validate

from research_agent.agent import prompts
from research_agent.agent.task_state import resume_requested
from research_agent.diagrams import DIAGRAM_SCHEMA


def clean_json(raw: str) -> str:
    return raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()


def skill_preview(result: dict, limit: int) -> str:
    resource = json.loads(result["content"][0]["text"])
    text = resource.get("untrusted_instructions", "")
    if len(text) > limit:
        resource["untrusted_instructions"] = text[:limit]
        resource["has_more"] = True
        resource["next_offset"] = limit
    return json.dumps(resource, ensure_ascii=False)


async def prepare_skills(request, tools, context, call_role):
    await tools.queue.put(
        {"type": "status", "stage": "routing", "message": "识别本轮任务与需要的技能"}
    )
    catalog = [
        {
            "name": s["name"],
            "description": s.get("description", ""),
            "files": list(s.get("files", {})),
        }
        for s in request.skills
    ]
    prior = request.previous_task
    saved_context = (
        "\n最近的研究任务供判断是否接续：\n" + json.dumps(prior.context(), ensure_ascii=False)
        if prior else ""
    )
    raw = await call_role(
        request,
        prompts.SKILL_ROUTER,
        context + saved_context + "\n可用技能目录：\n" + json.dumps(catalog, ensure_ascii=False),
        2,
    )
    try:
        routing = json.loads(clean_json(raw))
        request.general_task = routing.get("mode") == "general" and not request.documents
        request.linked_clues = routing.get("linked_clues") is True
        request.recommendations = routing.get("recommendations") is True
        assignee = routing.get("preferred_assignee")
        if assignee in ("supervisor", "investigate", "deep_analysis"):
            request.preferred_assignee = assignee
        relation = routing.get("task_relation")
        if prior and relation in ("continue", "revise"):
            request.task_relation = relation
        scope = routing.get("search_scope")
        if scope in ("focused", "standard", "broad"):
            request.search_scope = scope
        request.read_full_documents = routing.get("read_full_documents") is True
        needs_diagram = routing.get("diagram") is True
        selections = routing.get("skills", [])
        if not isinstance(selections, list):
            selections = []
    except (ValueError, AttributeError):
        selections, needs_diagram = [], False
    if prior and request.task_relation != "revise" and (
        request.resume_task or resume_requested(request.prompt)
    ):
        request.task_relation = "continue"
    if request.task_relation != "new":
        request.general_task = False
    if needs_diagram:
        request.general_task = False
    if request.linked_clues:
        request.general_task = request.recommendations = False
        request.search_scope = "broad"
    elif request.recommendations:
        request.search_scope = "focused"
    selected = {
        s["name"]: s
        for s in request.skills
        if not s.get("builtin") or (needs_diagram and s["name"] == "drawio")
    }
    for choice in selections[:5]:
        if not isinstance(choice, dict):
            continue
        if request.recommendations and choice.get("name") == "literature-review":
            continue
        skill = next((s for s in request.skills if s["name"] == choice.get("name")), None)
        if skill and (skill["name"] != "drawio" or needs_diagram):
            selected[skill["name"]] = skill
    for skill in selected.values():
        entry = await tools.invoke("read_skill", {"name": skill["name"]})
        context += "\n按需启用的技能入口（使用 read_skill 续读）：\n" + skill_preview(entry, 3000)
        choice = next(
            (c for c in selections if isinstance(c, dict) and c.get("name") == skill["name"]), {}
        )
        paths = choice.get("paths", [])
        for path in paths[:2] if isinstance(paths, list) else []:
            if (
                isinstance(path, str)
                and path in skill.get("files", {})
                and skill["files"][path]["content"] is not None
            ):
                resource = await tools.invoke("read_skill", {"name": skill["name"], "path": path})
                context += "\n相关技能资源（使用 read_skill 续读）：\n" + skill_preview(resource, 1600)
    if "drawio" in selected and needs_diagram:
        context += (
            "\n本项目绘图使用 create_diagram 的结构化参数，由运行时生成 SVG 和可用的 draw.io 附件。"
            "上游技能的布局和连线建议可参考。CLI、脚本与原始 XML 提交方式未注册。"
        )
    return context, needs_diagram


async def ensure_diagram(request, tools, content, call_role):
    """A requested diagram must become an actual artifact, not an invisible HTML answer."""
    if any(
        a["media_type"] in {"image/svg+xml", "application/vnd.jgraph.mxfile"}
        for a in tools.artifacts
    ):
        return
    failure = ""
    for _ in range(2):
        specification = await call_role(
            request,
            prompts.DIAGRAM,
            content
            + "\n生成工具 JSON Schema：\n"
            + json.dumps(DIAGRAM_SCHEMA, ensure_ascii=False)
            + "\n前次错误："
            + failure,
            2,
        )
        try:
            values = json.loads(clean_json(specification))
            validate(values, DIAGRAM_SCHEMA)
            result = await tools.invoke("create_diagram", values)
            if not result["is_error"]:
                return
            failure = json.dumps(result, ensure_ascii=False)
        except (ValueError, TypeError, ValidationError):
            failure = "图结构不是有效 JSON 或不符合 Schema，请按 Schema 重写。"
    from research_agent.agent.runtime import AgentFailure

    raise AgentFailure("图结构校验未通过，未能创建 SVG。调查与草稿已保留在轨迹中，请重试。")
