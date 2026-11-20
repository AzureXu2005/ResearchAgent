from itertools import pairwise
from xml.etree import ElementTree as ET

from research_agent.diagrams import layout_diagram, render_drawio, render_svg


def test_exports_share_routes_around_nodes_without_overlapping_segments():
    nodes = [
        {
            "id": key,
            "label": key,
            "stage": stage,
            "lane": lane,
            "group": "预训练" if lane < 2 else "推理",
            "type": kind,
        }
        for key, stage, lane, kind in [
            ("ecg", 0, 0, "input"),
            ("encoder", 1, 0, "process"),
            ("objective", 3, 0, "loss"),
            ("report", 0, 1, "input"),
            ("text", 1, 1, "process"),
            ("projection", 2, 1, "process"),
            ("prompt", 0, 2, "input"),
            ("frozen", 1, 2, "process"),
            ("score", 3, 2, "output"),
        ]
    ]
    edges = [
        {"source": a, "target": b, "style": style, "label": label}
        for a, b, style, label in [
            ("ecg", "encoder", "solid", ""),
            ("ecg", "objective", "solid", "ECG"),
            ("encoder", "objective", "solid", ""),
            ("objective", "encoder", "dashed", "反馈"),
            ("report", "text", "solid", ""),
            ("text", "projection", "solid", ""),
            ("projection", "objective", "solid", "对齐"),
            ("objective", "frozen", "dashed", "权重"),
            ("prompt", "frozen", "solid", ""),
            ("frozen", "score", "solid", ""),
        ]
    ]
    diagram = layout_diagram("ECG and report", nodes, edges)
    svg = ET.fromstring(render_svg(diagram))
    drawio = render_drawio(diagram)
    svg_links = svg.findall(".//{http://www.w3.org/2000/svg}polyline")
    xml_links = drawio.findall(".//mxCell[@edge='1']")
    assert len(svg_links) == len(xml_links) == len(edges)
    boxes = {item.id: item.rect for item in diagram.nodes}
    segments = {}
    for svg_edge, xml_edge in zip(svg_links, xml_links, strict=True):
        points = [tuple(map(int, p.split(","))) for p in svg_edge.attrib["points"].split()]
        style = dict(pair.split("=", 1) for pair in xml_edge.attrib["style"].split(";") if pair)

        def port(kind, terminal):
            x, y, w, h = boxes[xml_edge.attrib[terminal]]
            return (
                round(x + w * float(style[kind + "X"])),
                round(y + h * float(style[kind + "Y"])),
            )

        bends = [(int(p.attrib["x"]), int(p.attrib["y"])) for p in xml_edge.findall(".//mxPoint")]
        assert points == [port("exit", "source"), *bends, port("entry", "target")]
        assert ("stroke-dasharray" in svg_edge.attrib) == ("dashed" in style)
        for (x, y), (u, v) in pairwise(points):
            assert (x == u) != (y == v)
            horizontal = y == v
            line = (horizontal, y if horizontal else x)
            left, right = sorted((x, u) if horizontal else (y, v))
            for start, end in segments.setdefault(line, []):
                assert min(right, end) <= max(left, start)
            segments[line].append((left, right))
            for bx, by, w, h in boxes.values():
                if horizontal and by < y < by + h:
                    assert min(right, bx + w) <= max(left, bx)
                if not horizontal and bx < x < bx + w:
                    assert min(right, by + h) <= max(left, by)
