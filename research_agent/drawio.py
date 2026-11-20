"""Submit the shared diagram layout to the local draw.io MCP for a preview URL."""

import os
import re
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

from agents.mcp import MCPServerStdio

from research_agent.diagrams import Diagram, layout_diagram, render_drawio


async def create_drawio(settings, spec, *, diagram: Diagram | None = None):
    """Export editable XML using the same nodes and waypoints as the SVG."""
    entry = Path(settings.drawio_mcp_entry)
    if not settings.drawio_mcp_entry or not entry.is_file():
        raise ValueError("自托管 draw.io MCP 尚未配置 DRAWIO_MCP_ENTRY。")

    if diagram is None:
        diagram = layout_diagram(
            spec["title"], spec["nodes"], spec.get("edges", []), spec.get("description", "")
        )
    graph = render_drawio(diagram)
    xml = ET.tostring(graph, encoding="unicode")

    # Only pass the MCP process the environment needed to start Node and configure draw.io.
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "SystemRoot", "TEMP", "TMP", "HOME", "USERPROFILE"}
    }

    # 设置 draw.io MCP 服务需要的环境变量
    env.update(
        # 禁止自动打开本地浏览器
        DRAWIO_BROWSER="off",
        # 指定自托管 draw.io 服务地址
        DRAWIO_BASE_URL=settings.drawio_base_url,
        # 禁止图标服务
        DRAWIO_ICON_SERVICE_URL="off",
    )

    async with MCPServerStdio(
        params={"command": "node", "args": [str(entry.resolve())], "env": env},
        client_session_timeout_seconds=45,
    ) as server:
        result = await server.call_tool("open_drawio_xml", {"content": xml, "lightbox": True})

    if result.is_error:
        raise ValueError("draw.io MCP 未能生成预览。")
    text = "\n".join(getattr(item, "text", "") for item in result.content)
    links = re.findall(r'https?://[^\s<>"\)]+', text)
    base = urlsplit(settings.drawio_base_url)
    link = next(
        (
            u
            for u in links
            if (urlsplit(u).scheme, urlsplit(u).netloc) == (base.scheme, base.netloc)
        ),
        None,
    )
    if not link:
        raise ValueError("draw.io MCP 没有返回可验证的预览链接。")
    graph.set("data-preview-url", link)
    return ET.tostring(graph, encoding="unicode")
