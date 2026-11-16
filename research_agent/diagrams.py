"""Deterministic, escaped SVG graphs with explicit stages, branches and labelled edges.

Edge routing keeps every horizontal segment inside box-free tracks (above the first
lane, in the gaps between lanes, or below the last lane), so lines can never cross a
node box; each segment is registered and later segments pick the nearest free track,
so overlapping lines are avoided deterministically.
"""

import html
import unicodedata

NODE_W = 240
NODE_H = 150
STAGE_GAP = 400
LANE_GAP = 235
TOP = 110
TRACK_STEP = 14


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


def _tracks(lane_count: int) -> list[float]:
    """Box-free horizontal tracks: above the first lane, inside each inter-lane gap,
    and below the last lane. Node boxes never reach these bands."""
    tracks = [TOP - 20]
    for lane in range(1, lane_count):
        gap_bottom = TOP + lane * LANE_GAP  # top of the lower lane row
        tracks.extend(gap_bottom - 25 - TRACK_STEP * offset for offset in range(4))
    last_bottom = TOP + (lane_count - 1) * LANE_GAP + NODE_H
    tracks.extend(last_bottom + 30 + TRACK_STEP * offset for offset in range(10))
    return tracks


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
        k: (60 + stage_values.index(n["stage"]) * STAGE_GAP, TOP + lane_values.index(n["lane"]) * LANE_GAP)
        for k, n in parsed.items()
    }
    width = max(640, len(stage_values) * STAGE_GAP + 80)
    height = TOP + (len(lane_values) - 1) * LANE_GAP + NODE_H + 300
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
        f"<title>{html.escape(title)}</title><desc>{html.escape(description[:3000])}</desc>",
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10Z" fill="#526e99"/></marker></defs>',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#19345b">',
        f'<text x="40" y="40" font-size="22" font-weight="bold">{html.escape(title)}</text>',
        '<text x="40" y="68" font-size="12" fill="#697c94">实线：数据或执行流程　　虚线：训练约束 / 反馈（以边标签为准）</text>',
    ]
    # Validate edges before drawing anything.
    checked = []
    for value in edges:
        if isinstance(value, list):
            if len(value) != 2 or any(type(v) is not int for v in value):
                raise ValueError("连线需要有效的节点索引对。")
            edge = {"source": str(value[0]), "target": str(value[1]), "label": ""}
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
        checked.append((source, target, label, edge.get("style") == "dashed"))
    registry: dict[float, list[tuple[float, float]]] = {}
    track_list = _tracks(len(lane_values))
    boxes = [(x, y, x + NODE_W, y + NODE_H) for x, y in positions.values()]
    lane_of = {key: lane_values.index(node["lane"]) for key, node in parsed.items()}
    outgoing: dict[str, int] = {}
    incoming: dict[str, int] = {}
    labels = []

    def crosses_box(y: float, xmin: float, xmax: float) -> bool:
        return any(
            xmax + 2 > bx and xmin - 2 < bx2 and y > by - 2 and y < by2 + 2
            for bx, by, bx2, by2 in boxes
        )

    def free(y: float, xmin: float, xmax: float) -> bool:
        return all(
            other_xmax < xmin - 6 or other_xmin > xmax + 6
            for other_xmin, other_xmax in registry.get(y, [])
        )

    def pick_track(ideal: float, xmin: float, xmax: float) -> float:
        """Nearest free box-free track; when crowded, expand around `ideal` while
        skipping any channel that would cross a node box."""
        for candidate in sorted(track_list, key=lambda y: abs(y - ideal)):
            if free(candidate, xmin, xmax):
                registry.setdefault(candidate, []).append((xmin, xmax))
                return candidate
        shift = 0
        while shift < 2400:
            shift += TRACK_STEP
            for candidate in (ideal + shift, ideal - shift):
                if crosses_box(candidate, xmin, xmax) or not free(candidate, xmin, xmax):
                    continue
                registry.setdefault(candidate, []).append((xmin, xmax))
                return candidate
        raise ValueError("连线过于密集，无法排布，请减少节点与连线数量。")

    def slot(base_y: float, xmin: float, xmax: float) -> float:
        """Pick the free exit/entry height nearest the node center so stubs never
        coincide with straight lines or each other."""
        for offset in (0, -30, 30, -60, 60):
            candidate = base_y + offset
            if free(candidate, xmin, xmax):
                return candidate
        return base_y

    resolved = [
        (*item, *positions[item[0]], *positions[item[1]]) for item in checked
    ]  # (source, target, label, dashed, x1, y1, x2, y2)
    # Pass 1: straight same-row adjacent edges first, so routed edges can avoid them.
    for index, (source, target, label, dashed, x1, y1, x2, y2) in enumerate(resolved):
        if not (x2 > x1 and y1 == y2 and x2 - x1 == STAGE_GAP):
            continue
        sy = y1 + NODE_H / 2
        sx, tx = x1 + NODE_W, x2
        registry.setdefault(sy, []).append((sx, tx - 5))
        dash_attr = ' stroke-dasharray="6 4"' if dashed else ""
        out.append(
            f'<path d="M{sx} {sy} H{tx - 5}" fill="none" stroke="#526e99" stroke-width="1.7"'
            f' marker-end="url(#arrow)"{dash_attr}/>'
        )
        if label:
            wrapped = lines(label, 20)
            labels.append(
                f'<rect x="{(sx + tx) / 2 - 72}" y="{sy - 25}" width="144" '
                f'height="{len(wrapped) * 16 + 4}" rx="4" fill="white"/>'
            )
            labels.extend(
                f'<text x="{(sx + tx) / 2}" y="{sy - 13 + i * 16}" text-anchor="middle" font-size="11">{html.escape(line)}</text>'
                for i, line in enumerate(wrapped)
            )
    # Pass 2: every routed edge picks free stub slots and a free channel track.
    outgoing: dict[str, int] = {}
    incoming: dict[str, int] = {}
    for index, (source, target, label, dashed, x1, y1, x2, y2) in enumerate(resolved):
        if x2 > x1 and y1 == y2 and x2 - x1 == STAGE_GAP:
            continue
        sy, ty = y1 + NODE_H / 2, y2 + NODE_H / 2
        outgoing[source] = outgoing.get(source, 0) + 1
        incoming[target] = incoming.get(target, 0) + 1
        side_offset = (outgoing[source] % 3) * 10 + lane_of[source] * 8
        end_offset = (incoming[target] % 3) * 10 + lane_of[target] * 8
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        if x2 >= x1:
            # Forward flow: leave right, travel a free track, enter left.
            sx, tx = x1 + NODE_W, x2
            exit_y = slot(sy, sx - 2, sx + 32)
            entry_y = slot(ty, tx - 32, tx + 2)
            registry.setdefault(exit_y, []).append((sx - 2, sx + 32))
            registry.setdefault(entry_y, []).append((tx - 32, tx + 2))
            xmin = min(sx + 25 + side_offset, tx - 25 - end_offset)
            xmax = max(sx + 25 + side_offset, tx - 25 - end_offset)
            ideal = min(y1, y2) - 25  # gap above the lower of the two lanes
            channel = pick_track(ideal, xmin, xmax)
            path = (
                f"M{sx} {exit_y} H{sx + 25 + side_offset} V{channel} "
                f"H{tx - 25 - end_offset} V{entry_y} H{tx - 5}"
            )
            lx, ly = (sx + tx) / 2, channel - 10
        else:
            # Backward/feedback flow: leave right, go below both lanes, re-enter right.
            sx, tx = x1 + NODE_W, x2 + NODE_W
            exit_y = slot(sy, sx - 2, sx + 40)
            entry_y = slot(ty, tx - 2, tx + 28)
            registry.setdefault(exit_y, []).append((sx - 2, sx + 40))
            registry.setdefault(entry_y, []).append((tx - 2, tx + 28))
            xmin = min(sx + 35 + side_offset, tx + 20 + end_offset)
            xmax = max(sx + 35 + side_offset, tx + 20 + end_offset)
            ideal = max(y1, y2) + NODE_H + 30
            channel = pick_track(ideal, xmin, xmax)
            path = (
                f"M{sx} {exit_y} H{sx + 35 + side_offset} V{channel} "
                f"H{tx + 20 + end_offset} V{entry_y} H{tx + 5}"
            )
            lx, ly = (sx + tx) / 2 + 25, channel - 10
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
            f'<rect x="{x}" y="{y}" width="{NODE_W}" height="{NODE_H}" rx="12" fill="{colors.get(node.get("type"), "#f4f7fd")}" stroke="#a8bedc"/>'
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
