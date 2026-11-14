import pytest
from defusedxml.ElementTree import fromstring

from research_agent.diagrams import render_diagram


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
