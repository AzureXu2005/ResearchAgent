"""Lay out a research diagram once, then export the same scene to SVG and draw.io."""

import html
import unicodedata
from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise
from xml.etree import ElementTree as ET

STEP = 12
NODE_W, NODE_H = 192, 108
STAGE_PITCH, LANE_PITCH = 288, 180
INK, MUTED, WIRE = "#162840", "#50627a", "#647991"
FONT = "Microsoft YaHei, Noto Sans CJK SC, sans-serif"
Point = tuple[int, int]
Rect = tuple[int, int, int, int]
PALETTE = {
    "input": ("#eaf3ff", "#2366a6", "↳"),
    "process": ("none", "#315e84", "·"),
    "fusion": ("#e3f3f1", "#18746d", "⊕"),
    "loss": ("#fff2df", "#8a5825", "ƒ"),
    "output": ("#e2f3e9", "#206849", "↗"),
}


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


@dataclass
class Shape:
    id: str
    rect: Rect
    fill: str
    stroke: str = "none"
    radius: int = 0


@dataclass
class Caption:
    rect: Rect
    text: str
    size: int
    color: str = INK
    bold: bool = False
    centered: bool = False
    parent: str = "1"


@dataclass
class Connection:
    source: str
    target: str
    points: list[Point]
    dashed: bool
    label: str


@dataclass
class Diagram:
    title: str
    description: str
    width: int
    height: int
    panels: list[Shape]
    nodes: list[Shape]
    captions: list[Caption]
    edges: list[Connection]


def _unit_edges(points):
    return [tuple(sorted((a, b))) for a, b in pairwise(points)]


def _corners(points: list[Point]) -> list[Point]:
    return [
        p
        for i, p in enumerate(points)
        if i in (0, len(points) - 1) or (points[i - 1][0] == p[0]) != (p[0] == points[i + 1][0])
    ]


def _ports(box: Rect, toward: Rect, used: set[Point], blocked, occupied):
    x, y, w, h = box
    dx, dy = toward[0] - x, toward[1] - y
    horizontal = ("right", "left") if dx >= 0 else ("left", "right")
    vertical = ("bottom", "top") if dy >= 0 else ("top", "bottom")
    first, second = (horizontal, vertical) if abs(dx) >= abs(dy) else (vertical, horizontal)
    for side in (first[0], second[0], second[1], first[1]):
        for offset in (0, -STEP, STEP, -2 * STEP, 2 * STEP, -3 * STEP, 3 * STEP):
            cy = y + (h // (2 * STEP)) * STEP + offset
            cx = x + w // 2 + offset
            p, q = {
                "right": ((x + w, cy), (x + w + STEP, cy)),
                "left": ((x, cy), (x - STEP, cy)),
                "top": ((cx, y), (cx, y - STEP)),
                "bottom": ((cx, y + h), (cx, y + h + STEP)),
            }[side]
            if p not in used and q not in blocked and q not in occupied:
                yield p, q
                break


def _route(boxes, start, end, bounds, used, occupied) -> list[Point]:
    """Grid A* avoids node interiors and shared segments, and penalizes crossings."""
    left, top, right, bottom = bounds
    state = (start, None)
    best = {state: 0}
    previous = {}
    heap = [(0, 0, 0, state)]
    serial = 0
    while heap:
        _, score, _, state = heappop(heap)
        point, axis = state
        if score != best[state]:
            continue
        if point == end:
            path = [point]
            while state in previous:
                state = previous[state]
                path.append(state[0])
            return path[::-1]
        x, y = point
        for ox, oy in ((STEP, 0), (0, STEP), (-STEP, 0), (0, -STEP)):
            nxt = (x + ox, y + oy)
            if not (left <= nxt[0] <= right and top <= nxt[1] <= bottom):
                continue
            if nxt in boxes or tuple(sorted((point, nxt))) in used:
                continue
            direction = 0 if ox else 1
            if point in occupied and axis is not None and axis != direction:
                continue
            cost = score + STEP + (18 if axis is not None and direction != axis else 0)
            if nxt in occupied:
                cost += 240
            key = (nxt, direction)
            if cost >= best.get(key, float("inf")):
                continue
            best[key] = cost
            previous[key] = state
            serial += 1
            estimate = abs(end[0] - nxt[0]) + abs(end[1] - nxt[1])
            heappush(heap, (cost + estimate, cost, serial, key))
    return []


def _connect(nodes, edges, bounds, obstacles):
    used, occupied, ports = set(), set(), set()
    blocked = {
        (x, y)
        for left, top, w, h in obstacles.values()
        for x in range(left, left + w + 1, STEP)
        for y in range(top, top + h + 1, STEP)
    }
    result = []
    # Place short links first so a long feedback line cannot consume their direct path.
    order = sorted(
        edges,
        key=lambda e: (
            e.dashed,
            sum(abs(a - b) for a, b in zip(nodes[e.source][:2], nodes[e.target][:2], strict=True)),
        ),
    )
    for edge in order:
        start_box, end_box = nodes[edge.source], nodes[edge.target]
        path = []
        for start, start_out in _ports(start_box, end_box, ports, blocked, occupied):
            for end, end_out in _ports(end_box, start_box, ports, blocked, occupied):
                route = _route(blocked, start_out, end_out, bounds, used, occupied)
                if route:
                    path = [start, *route, end]
                    break
            if path:
                break
        if not path:
            raise ValueError("图的连线过密。请合并细碎步骤或把局部细节拆成子图。")
        used.update(_unit_edges(path))
        occupied.update(path)
        ports.update((path[0], path[-1]))
        edge.points = _corners(path)
        blocked.update(edge.points[1:-1])
        result.append(edge)
    return result


def _intersects(a: Rect, b: Rect) -> bool:
    x, y, w, h = a
    bx, by, bw, bh = b
    return x < bx + bw and bx < x + w and y < by + bh and by < y + h


def _edge_captions(edges, obstacles, width, height, names):
    # Edge labels are placed away from every wire, node, and other edge label.
    segments = [
        (min(x, u) - 2, min(y, v) - 2, abs(x - u) + 4, abs(y - v) + 4)
        for edge in edges
        for (x, y), (u, v) in pairwise(edge.points)
    ]
    used = [*obstacles, *segments]
    overflow_y = height - 6
    for edge in edges:
        if not edge.label:
            continue
        candidates = []
        wrapped = lines(edge.label, 24)
        w = min(
            156,
            12
            + max(
                sum(11 if unicodedata.east_asian_width(c) in "WF" else 7 for c in line)
                for line in wrapped
            ),
        )
        h = 16 * len(wrapped)
        for (x, y), (u, v) in pairwise(edge.points):
            length = abs(x - u) + abs(y - v)
            if y == v:
                for shift in (0, -24, 24):
                    lx = (x + u - w) // 2 + shift
                    candidates.extend(
                        [(length, (lx, y - h - 5, w, h)), (length, (lx, y + 5, w, h))]
                    )
            else:
                ly = (y + v - h) // 2
                candidates.extend([(length, (x + 6, ly, w, h)), (length, (x - w - 6, ly, w, h))])
        for _, rect in sorted(candidates, key=lambda item: -item[0]):
            x, y, w, h = rect
            if x < 12 or y < 72 or x + w > width - 12 or y + h > height - 12:
                continue
            if any(_intersects(rect, b) for b in used):
                continue
            used.append(rect)
            for i, line in enumerate(wrapped):
                yield Caption((x, y + 16 * i, w, 16), line, 11, MUTED, centered=True)
            break
        else:
            # Dense local regions can still retain the data label in a note below the graphic.
            note = f"{names[edge.source]} → {names[edge.target]}  ·  {edge.label}"
            for line in lines(note, (width - 48) // 7):
                yield Caption((24, overflow_y, width - 48, 16), line, 11, MUTED)
                overflow_y += 16


def layout_diagram(title: str, nodes: list, edges: list, description: str = "") -> Diagram:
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
        key, stage, lane = (node.get(k) for k in ("id", "stage", "lane"))
        if (
            not isinstance(key, str)
            or not 1 <= len(key) <= 40
            or key in parsed
            or type(stage) is not int
            or not 0 <= stage <= 23
            or type(lane) is not int
            or not 0 <= lane <= 5
            or (stage, lane) in slots
        ):
            raise ValueError("节点ID需唯一，stage为0–23，lane为0–5；节点不能占用相同网格。")
        for field, limit in (("label", 80), ("detail", 160), ("group", 32)):
            if not isinstance(node.get(field, ""), str) or len(node.get(field, "")) > limit:
                raise ValueError(f"节点{field}过长或格式无效。")
        if not node.get("label"):
            raise ValueError("节点需要明确标签。")
        slots.add((stage, lane))
        parsed[key] = node

    checked, seen = [], set()
    for item in edges:
        if isinstance(item, list):
            if len(item) != 2 or any(type(v) is not int for v in item):
                raise ValueError("连线需要有效的节点索引对。")
            item = {"source": str(item[0]), "target": str(item[1])}
        source, target = item.get("source"), item.get("target")
        label, dashed = item.get("label", ""), item.get("style") == "dashed"
        if (
            source not in parsed
            or target not in parsed
            or source == target
            or not isinstance(label, str)
            or len(label) > 60
        ):
            raise ValueError("连线端点必须存在且不同，边标签最多60字符。")
        identity = source, target, label, dashed
        if identity not in seen:
            seen.add(identity)
            checked.append(Connection(source, target, [], dashed, label))

    lanes = sorted({n["lane"] for n in parsed.values()})
    stages = sorted({n["stage"] for n in parsed.values()})
    groups = {}
    for lane in lanes:
        names = {n.get("group", "").strip() for n in parsed.values() if n["lane"] == lane}
        groups[lane] = next(iter(names)) if len(names) == 1 else ""
    grouped = any(groups.values())
    left = 120 if grouped else 48
    width = max(480, left + (len(stages) - 1) * STAGE_PITCH + NODE_W + 60)
    y, row_y, sections = 120, {}, []
    for lane in lanes:
        group = groups[lane]
        if sections and group != sections[-1][0]:
            y += 36
        row_y[lane] = y
        if sections and group == sections[-1][0]:
            sections[-1][2] = y
        else:
            sections.append([group, y, y])
        y += LANE_PITCH
    height = y + 24
    panels, shapes = [], []
    captions = [Caption((24, 18, width - 48, 36), title, 25, bold=True)]
    obstacles = []
    if any(e.dashed for e in checked):
        captions.append(
            Caption(
                (24, 57, width - 48, 18),
                "实线  数据流    ·    虚线  训练约束 / 状态传递",
                12,
                MUTED,
            )
        )
        obstacles.append((24, 57, width - 48, 18))
    for index, (group, first, last) in enumerate(sections):
        if group:
            panels.append(
                Shape(
                    f"panel-{index}",
                    (12, first - 30, width - 24, last - first + NODE_H + 60),
                    "#f4f8fc" if index % 2 == 0 else "#f6faf8",
                    radius=16,
                )
            )
            for i, line in enumerate(lines(group, 12)):
                box = (24, first - 4 + i * 17, 80, 17)
                captions.append(Caption(box, line, 12, "#315e84", bold=True))
                obstacles.append(box)
    positions = {}
    degree = Counter(e.source for e in checked) + Counter(e.target for e in checked)
    for key, node in parsed.items():
        x = left + stages.index(node["stage"]) * STAGE_PITCH
        y = row_y[node["lane"]]
        box = (x, y, NODE_W, NODE_H)
        positions[key] = box
        fill, accent, mark = PALETTE.get(node.get("type"), PALETTE["process"])
        # Core operations use open typographic blocks; inputs, merges and objectives use color accents.
        shapes.append(Shape("node-" + key, box, fill, radius=14))
        parent = "node-" + key
        captions.append(Caption((x + 14, y + 9, 22, 20), mark, 17, accent, True, parent=parent))
        if node.get("group") and groups[node["lane"]] != node["group"].strip():
            captions.append(
                Caption((x + 42, y + 9, 140, 20), node["group"], 10, MUTED, parent=parent)
            )
        heading = lines(node["label"], 24)
        detail = lines(node["detail"], 30) if node.get("detail") else []
        if len(heading) > 2 or len(detail) > 3 or len(heading) + len(detail) > 4:
            raise ValueError("节点文案过长。请保留短名称和一项核心说明，其余细节放在正文。")
        for i, text in enumerate(heading):
            captions.append(
                Caption((x + 14, y + 31 + i * 17, 164, 17), text, 14, INK, True, parent=parent)
            )
        for i, text in enumerate(detail):
            captions.append(
                Caption(
                    (x + 14, y + 34 + len(heading) * 17 + i * 14, 164, 14),
                    text,
                    11,
                    MUTED,
                    parent=parent,
                )
            )
        if not degree[key] and fill == "none":
            shapes[-1].fill = "#f4f8fc"

    # Obstacles in the left-side panel gutter also keep wires clear of section headings.
    routing_boxes = {**positions}
    for index, box in enumerate(obstacles):
        if box[1] >= 90:
            x, y, w, h = box
            routing_boxes[f"caption-{index}"] = (
                x // STEP * STEP,
                y // STEP * STEP,
                (w + 2 * STEP - 1) // STEP * STEP,
                (h + 2 * STEP - 1) // STEP * STEP,
            )
    routed = _connect(positions, checked, (12, 84, width - 12, height - 12), routing_boxes)
    names = {key: node["label"] for key, node in parsed.items()}
    captions.extend(_edge_captions(routed, [*positions.values(), *obstacles], width, height, names))
    height = max(height, max(y + h + 12 for _, y, _, h in (c.rect for c in captions)))
    return Diagram(title, description, width, height, panels, shapes, captions, routed)


def render_svg(diagram: Diagram) -> str:
    esc = html.escape
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {diagram.width} {diagram.height}" width="{diagram.width}" height="{diagram.height}" role="img">',
        f"<title>{esc(diagram.title)}</title><desc>{esc(diagram.description[:3000])}</desc>",
        f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10Z" fill="{WIRE}"/></marker></defs>',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<g font-family="{FONT}">',
    ]

    def shape(item):
        x, y, w, h = item.rect
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{item.radius}" fill="{item.fill}" stroke="{item.stroke}"/>'

    parts.extend(shape(item) for item in diagram.panels)
    for edge in diagram.edges:
        points = " ".join(f"{x},{y}" for x, y in edge.points)
        dash = ' stroke-dasharray="6 4"' if edge.dashed else ""
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{WIRE}" stroke-width="1.6" stroke-linejoin="round" marker-end="url(#arrow)"{dash}/>'
        )
    parts.extend(shape(item) for item in diagram.nodes)
    for c in diagram.captions:
        x, y, w, h = c.rect
        parts.append(
            f'<text x="{x + w / 2 if c.centered else x}" y="{y + h / 2}" dominant-baseline="central" '
            f'text-anchor="{"middle" if c.centered else "start"}" font-size="{c.size}" '
            f'font-weight="{"bold" if c.bold else "normal"}" fill="{c.color}">{esc(c.text)}</text>'
        )
    return "".join(parts) + "</g></svg>"


def render_drawio(diagram: Diagram) -> ET.Element:
    graph = ET.Element("mxGraphModel", grid="0", page="0", background="#ffffff")
    root = ET.SubElement(graph, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")
    boxes = {s.id: s.rect for s in diagram.nodes}

    def vertex(key, rect, style, value="", parent="1"):
        x, y, w, h = rect
        cell = ET.SubElement(
            root, "mxCell", id=key, parent=parent, vertex="1", style=style, value=value
        )
        ET.SubElement(
            cell,
            "mxGeometry",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            attrib={"as": "geometry"},
        )

    for item in [*diagram.panels, *diagram.nodes]:
        vertex(
            item.id,
            item.rect,
            f"rounded=1;absoluteArcSize=1;arcSize={2 * item.radius};fillColor={item.fill};strokeColor={item.stroke};html=0;",
        )
    for i, edge in enumerate(diagram.edges):
        source, target = "node-" + edge.source, "node-" + edge.target
        style = f"noEdgeStyle=1;rounded=0;html=0;endArrow=block;endFill=1;endSize=7;strokeWidth=1.6;strokeColor={WIRE};"
        if edge.dashed:
            style += "dashed=1;dashPattern=6 4;"
        for name, key, (x, y) in (
            ("exit", source, edge.points[0]),
            ("entry", target, edge.points[-1]),
        ):
            bx, by, bw, bh = boxes[key]
            style += f"{name}X={(x - bx) / bw};{name}Y={(y - by) / bh};{name}Perimeter=0;"
        cell = ET.SubElement(
            root,
            "mxCell",
            id=f"edge-{i}",
            parent="1",
            edge="1",
            source=source,
            target=target,
            style=style,
        )
        geo = ET.SubElement(cell, "mxGeometry", relative="1", attrib={"as": "geometry"})
        if len(edge.points) > 2:
            waypoints = ET.SubElement(geo, "Array", attrib={"as": "points"})
            for x, y in edge.points[1:-1]:
                ET.SubElement(waypoints, "mxPoint", x=str(x), y=str(y))
    for i, c in enumerate(diagram.captions):
        x, y, w, h = c.rect
        if c.parent in boxes:
            bx, by, _, _ = boxes[c.parent]
            x, y = x - bx, y - by
        vertex(
            f"text-{i}",
            (x, y, w, h),
            f"text;html=0;spacing=0;align={'center' if c.centered else 'left'};verticalAlign=middle;"
            f"fontSize={c.size};fontFamily={FONT};fontColor={c.color};fontStyle={int(c.bold)};",
            c.text,
            c.parent,
        )
    return graph


def render_diagram(title: str, nodes: list, edges: list, description: str = "") -> str:
    return render_svg(layout_diagram(title, nodes, edges, description))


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
