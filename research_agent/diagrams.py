"""Deterministic, escaped SVG graphs with explicit stages, branches and labelled edges."""

import html
import unicodedata


def lines(text: str, width: int) -> list[str]:
    result, line, used = [], "", 0
    for char in text:
        size = 2 if unicodedata.east_asian_width(char) in "WF" else 1
        if char == "\n" or used + size > width:
            result.append(line)
            line, used = "", 0
        if char != "\n":
            line += char
            used += size
    return result + [line]


def render_diagram(title: str, nodes: list, edges: list, description: str = "") -> str:
    if (
        not isinstance(title, str)
        or not 1 <= len(title) <= 80
        or not 1 <= len(nodes) <= 24
        or len(edges) > 50
    ):
        raise ValueError("图标题需1–80字符，节点1–24个，连线最多50条。")
    parsed, slots = {}, set()
    for index, value in enumerate(nodes):
        node = (
            {"id": str(index), "label": value, "stage": index, "lane": 0}
            if isinstance(value, str)
            else dict(value)
        )
        key, stage, lane = node.get("id"), node.get("stage"), node.get("lane")
        if (
            not isinstance(key, str)
            or not key
            or len(key) > 40
            or key in parsed
            or type(stage) is not int
            or type(lane) is not int
            or not 0 <= stage <= 23
            or not 0 <= lane <= 5
            or (stage, lane) in slots
        ):
            raise ValueError("节点id需唯一，stage为0–23，lane为0–5；节点不能占用相同网格。")
        for field, maximum in [("label", 80), ("detail", 160), ("group", 32)]:
            if not isinstance(node.get(field, ""), str) or len(node.get(field, "")) > maximum:
                raise ValueError(f"节点{field}过长或格式无效。")
        if not node.get("label"):
            raise ValueError("节点需要明确标签。")
        slots.add((stage, lane))
        parsed[key] = node
    stage_values = sorted({n["stage"] for n in parsed.values()})
    lane_values = sorted({n["lane"] for n in parsed.values()})
    positions = {
        k: (60 + stage_values.index(n["stage"]) * 400, 110 + lane_values.index(n["lane"]) * 235)
        for k, n in parsed.items()
    }
    width, height = max(640, len(stage_values) * 400 + 80), len(lane_values) * 235 + 160
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
        f"<title>{html.escape(title)}</title><desc>{html.escape(description[:3000])}</desc>",
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10Z" fill="#526e99"/></marker></defs>',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#19345b">',
        f'<text x="40" y="40" font-size="22" font-weight="bold">{html.escape(title)}</text>',
        '<text x="40" y="68" font-size="12" fill="#697c94">实线：数据或执行流程　　虚线：训练约束 / 反馈（以边标签为准）</text>',
    ]
    labels = []
    for index, value in enumerate(edges):
        if isinstance(value, list):
            if len(value) != 2 or any(type(v) is not int for v in value):
                raise ValueError("连线需要有效的节点索引对。")
            edge = {"source": str(value[0]), "target": str(value[1])}
        else:
            edge = value
        source, target = edge.get("source"), edge.get("target")
        label = edge.get("label", "")
        if (
            source not in parsed
            or target not in parsed
            or source == target
            or not isinstance(label, str)
            or len(label) > 60
        ):
            raise ValueError("连线端点必须存在且不同，边标签最多60字符。")
        x1, y1 = positions[source]
        x2, y2 = positions[target]
        y1 += 75
        y2 += 75
        if x2 > x1:
            sx, tx = x1 + 240, x2
            if y1 == y2 and x2 - x1 == 400:
                path = f"M{sx} {y1} H{tx - 5}"
                lx, ly = (sx + tx) / 2, y1 - 12
            else:
                channel = min(y1, y2) - 105 + (index % 3) * 10
                path = f"M{sx} {y1} H{sx + 25} V{channel} H{tx - 25} V{y2} H{tx - 5}"
                lx, ly = (sx + tx) / 2, channel - 10
        else:
            sx, tx = x1 + 240, x2 + 240
            channel = max(y1, y2) + 100 + (index % 3) * 10
            path = f"M{sx} {y1} H{sx + 35} V{channel} H{tx + 20} V{y2} H{tx + 5}"
            lx, ly = (sx + tx) / 2 + 25, channel - 10
        dash = ' stroke-dasharray="6 4"' if edge.get("style") == "dashed" else ""
        out.append(
            f'<path d="{path}" fill="none" stroke="#526e99" stroke-width="1.7" marker-end="url(#arrow)"{dash}/>'
        )
        if label:
            wrapped = lines(label, 20)
            labels.append(
                f'<rect x="{lx - 72}" y="{ly - 13}" width="144" height="{len(wrapped) * 16 + 4}" rx="4" fill="white"/>'
            )
            labels.extend(
                f'<text x="{lx}" y="{ly + i * 16}" text-anchor="middle" font-size="11">{html.escape(line)}</text>'
                for i, line in enumerate(wrapped)
            )
    colors = {
        "input": "#e9f1ff",
        "process": "#f4f7fd",
        "fusion": "#e5f6f4",
        "loss": "#fff3e1",
        "output": "#eaf0ff",
    }
    for key, node in parsed.items():
        x, y = positions[key]
        out.append(
            f'<rect x="{x}" y="{y}" width="240" height="150" rx="12" fill="{colors.get(node.get("type"), "#f4f7fd")}" stroke="#a8bedc"/>'
        )
        group = node.get("group", "")
        if group:
            out.append(
                f'<text x="{x + 12}" y="{y + 19}" font-size="10" fill="#536c94">{html.escape(group)}</text>'
            )
        title_lines, detail_lines = lines(node["label"], 28), lines(node.get("detail", ""), 34)
        if (
            len(title_lines) > 3
            or len(detail_lines) > 4
            or 48 + len(title_lines) * 20 + (len(detail_lines) - 1) * 16 > 140
        ):
            raise ValueError("节点文字无法完整排入框内，请缩短标签/细节，或拆成多个节点。")
        for i, line in enumerate(title_lines):
            out.append(
                f'<text x="{x + 120}" y="{y + 42 + i * 20}" text-anchor="middle" font-size="14" font-weight="bold">{html.escape(line)}</text>'
            )
        for i, line in enumerate(detail_lines):
            out.append(
                f'<text x="{x + 120}" y="{y + 48 + len(title_lines) * 20 + i * 16}" text-anchor="middle" font-size="11" fill="#486080">{html.escape(line)}</text>'
            )
    out.extend(labels)
    out.append("</g></svg>")
    return "".join(out)


DIAGRAM_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "name": {"type": "string"},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "detail": {"type": "string"},
                    "stage": {"type": "integer", "minimum": 0, "maximum": 23},
                    "lane": {"type": "integer", "minimum": 0, "maximum": 5},
                    "group": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["input", "process", "fusion", "loss", "output"],
                    },
                },
                "required": ["id", "label", "stage", "lane"],
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "label": {"type": "string"},
                    "style": {"type": "string", "enum": ["solid", "dashed"]},
                },
                "required": ["source", "target", "label"],
            },
        },
    },
    "required": ["title", "nodes", "edges"],
}
