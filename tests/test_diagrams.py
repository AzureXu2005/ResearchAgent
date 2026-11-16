import re

import pytest
from defusedxml.ElementTree import fromstring

from research_agent.diagrams import LANE_GAP, NODE_H, NODE_W, STAGE_GAP, TOP, render_diagram


def test_branching_svg_retains_labels_and_training_edges():
    nodes = [
        {"id": "a", "label": "Input", "stage": 0, "lane": 1},
        {
            "id": "b",
            "label": "ECG <encoder>",
            "detail": "1D signal to vector",
            "stage": 1,
            "lane": 0,
        },
        {"id": "c", "label": "Text encoder", "stage": 1, "lane": 2},
        {"id": "d", "label": "Alignment", "type": "loss", "stage": 2, "lane": 1},
    ]
    edges = [
        {"source": "a", "target": "b", "label": "ECG"},
        {"source": "a", "target": "c", "label": "Report"},
        {"source": "b", "target": "d", "label": "vector"},
        {"source": "d", "target": "b", "label": "gradient", "style": "dashed"},
    ]
    svg = render_diagram("Parallel branches", nodes, edges)
    root = fromstring(svg)
    assert "ECG &lt;encoder&gt;" in svg and 'stroke-dasharray="6 4"' in svg
    assert all(edge["label"] in svg for edge in edges)
    assert root.attrib["width"] != root.attrib["height"]
    nodes[2]["lane"] = 0
    with pytest.raises(ValueError):
        render_diagram("overlap", nodes, edges)


def _horizontal_segments(d: str):
    tokens = re.findall(r"([MHV])\s*([\d.]+)(?:\s+([\d.]+))?", d)
    segments, x, y = [], 0.0, 0.0
    for command, first, second in tokens:
        value = float(first)
        if command == "M":
            x, y = value, float(second)
        elif command == "H":
            segments.append((y, min(x, value), max(x, value)))
            x = value
        elif command == "V":
            y = value
    return segments


def test_edge_routing_never_crosses_boxes_nor_overlaps_lines():
    nodes = [
        {"id": "a", "label": "输入", "stage": 0, "lane": 0},
        {"id": "b", "label": "时域编码", "stage": 1, "lane": 0},
        {"id": "c", "label": "频域编码", "stage": 1, "lane": 1},
        {"id": "d", "label": "时域特征", "stage": 2, "lane": 0},
        {"id": "e", "label": "对比损失", "type": "loss", "stage": 2, "lane": 1},
        {"id": "f", "label": "下游评估", "stage": 3, "lane": 1},
    ]
    edges = [
        {"source": "a", "target": "b", "label": "波形"},
        {"source": "a", "target": "c", "label": "STFT"},
        {"source": "b", "target": "d", "label": "特征"},
        {"source": "c", "target": "e", "label": "特征"},
        {"source": "b", "target": "e", "label": "投影"},
        {"source": "d", "target": "f", "label": "评估"},
        {"source": "e", "target": "b", "label": "梯度", "style": "dashed"},
        {"source": "f", "target": "b", "label": "反馈", "style": "dashed"},
    ]
    svg = render_diagram("Crossing edges", nodes, edges)
    stage_index = {n["stage"] for n in nodes}
    lane_index = {n["lane"] for n in nodes}
    stage_values = sorted(stage_index)
    lane_values = sorted(lane_index)
    boxes = [
        (60 + stage_values.index(n["stage"]) * STAGE_GAP,
         TOP + lane_values.index(n["lane"]) * LANE_GAP)
        for n in nodes
    ]
    segments = []
    for match in re.finditer(r'<path d="([^"]+)"', svg):
        segments.extend(_horizontal_segments(match.group(1)))
    assert segments
    for y, xmin, xmax in segments:
        for x, top in boxes:
            crossing = xmax > x and xmin < x + NODE_W and y > top - 2 and y < top + NODE_H + 2
            assert not crossing, f"horizontal segment (y={y}, x={xmin}-{xmax}) crosses box at ({x}, {top})"
    for i, (y1, x1min, x1max) in enumerate(segments):
        for y2, x2min, x2max in segments[i + 1 :]:
            overlapping = abs(y1 - y2) < 8 and x1max > x2min and x2max > x1min
            assert not overlapping, f"segments overlap: ({y1}, {x1min}-{x1max}) vs ({y2}, {x2min}-{x2max})"
