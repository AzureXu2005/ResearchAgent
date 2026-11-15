"""Draw.io XML sent through the official, locally hosted MCP tool server."""

import os
import re
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

from agents.mcp import MCPServerStdio

from research_agent.diagrams import render_diagram


async def create_drawio(settings, spec):
    # Reuse bounds/graph validation, but the SVG renderer is not the output provider.
    render_diagram(spec["title"], spec["nodes"], spec.get("edges", []))
    entry = Path(settings.drawio_mcp_entry)
    if not settings.drawio_mcp_entry or not entry.is_file():
        raise ValueError("自托管 draw.io MCP 尚未配置 DRAWIO_MCP_ENTRY；未回退到旧 SVG 工具。")
    graph = ET.Element("mxGraphModel")
    root = ET.SubElement(graph, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")
    for index, node in enumerate(spec["nodes"]):
        if isinstance(node, str):
            node = {"id": str(index), "label": node, "stage": index, "lane": 0}
        cell = ET.SubElement(root, "mxCell", id="n-" + node["id"], parent="1", vertex="1",
            value=node["label"] + "\n" + node.get("detail", ""),
            style="rounded=1;whiteSpace=wrap;html=0;fillColor=#eaf0ff;strokeColor=#3269df;")
        ET.SubElement(cell, "mxGeometry", x=str(60 + node["stage"] * 340),
            y=str(60 + node["lane"] * 200), width="240", height="120", attrib={"as": "geometry"})
    for i, edge in enumerate(spec.get("edges", [])):
        if isinstance(edge, list):
            edge = {"source": str(edge[0]), "target": str(edge[1])}
        cell = ET.SubElement(root, "mxCell", id=f"e-{i}", parent="1", edge="1",
            source="n-" + edge["source"], target="n-" + edge["target"], value=edge.get("label", ""),
            style="edgeStyle=orthogonalEdgeStyle;rounded=1;html=0;endArrow=block;"
                  + ("dashed=1;" if edge.get("style") == "dashed" else ""))
        ET.SubElement(cell, "mxGeometry", relative="1", attrib={"as": "geometry"})
    xml = ET.tostring(graph, encoding="unicode")
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "SystemRoot", "TEMP", "TMP", "HOME", "USERPROFILE"}}
    env.update(DRAWIO_BROWSER="off", DRAWIO_BASE_URL=settings.drawio_base_url,
               DRAWIO_ICON_SERVICE_URL="off")
    async with MCPServerStdio(params={"command": "node", "args": [str(entry.resolve())], "env": env},
                             client_session_timeout_seconds=45) as server:
        result = await server.call_tool("open_drawio_xml", {"content": xml, "lightbox": True})
    if result.is_error:
        raise ValueError("draw.io MCP 未能生成图，请检查服务日志。")
    text = "\n".join(getattr(item, "text", "") for item in result.content)
    links = re.findall(r'https?://[^\s<>"\)]+', text)
    link = next((u for u in links if urlsplit(u).netloc == urlsplit(settings.drawio_base_url).netloc), None)
    if not link:
        raise ValueError("draw.io MCP 没有返回可验证的预览链接。")
    graph.set("data-preview-url", link)
    return ET.tostring(graph, encoding="unicode")
