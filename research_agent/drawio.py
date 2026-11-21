"""Submit the shared diagram layout to the local draw.io MCP for a preview URL."""

import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from shutil import which
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

from agents.mcp import MCPServerStdio

from research_agent.diagrams import Diagram, layout_diagram, render_drawio


class DrawioError(RuntimeError):
    """A safe diagnostic for operators and the tool trace."""


@asynccontextmanager
async def _drawio_server(settings):
    if not settings.drawio_mcp_entry:
        raise DrawioError("未设置 DRAWIO_MCP_ENTRY。")
    entry = Path(settings.drawio_mcp_entry)
    if not entry.is_file():
        raise DrawioError(
            "DRAWIO_MCP_ENTRY 指向的文件不存在。请在部署目录安装 @drawio/mcp 并核对入口路径。"
        )
    node = which(settings.drawio_mcp_node)
    if not node:
        raise DrawioError("服务找不到可执行的 Node.js。请将 DRAWIO_MCP_NODE 设为 node 的绝对路径。")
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

    try:
        async with MCPServerStdio(
            params={
                "command": str(Path(node).absolute()),
                "args": [str(entry.resolve())],
                "env": env,
            },
            client_session_timeout_seconds=20,
        ) as server:
            yield server
    except DrawioError:
        raise
    except Exception as exc:
        raise DrawioError(
            f"draw.io MCP 子进程启动或调用失败（{type(exc).__name__}）。请查看服务日志。"
        ) from exc


async def create_drawio(settings, spec, *, diagram: Diagram | None = None):
    """Export editable XML and attach a preview link from the MCP server."""
    base = urlsplit(settings.drawio_base_url)
    if base.scheme not in {"http", "https"} or not base.hostname:
        raise DrawioError("DRAWIO_BASE_URL 必须是浏览器可访问的 HTTP(S) 编辑器地址。")
    if diagram is None:
        diagram = layout_diagram(
            spec["title"], spec["nodes"], spec.get("edges", []), spec.get("description", "")
        )
    graph = render_drawio(diagram)
    xml = ET.tostring(graph, encoding="unicode")
    async with _drawio_server(settings) as server:
        result = await server.call_tool("open_drawio_xml", {"content": xml, "lightbox": True})
    if result.is_error:
        raise DrawioError("draw.io MCP 拒绝生成预览。请核对 MCP 版本和服务日志。")
    text = "\n".join(getattr(item, "text", "") for item in result.content)
    links = re.findall(r'https?://[^\s<>"\)]+', text)
    link = next(
        (
            u
            for u in links
            if (urlsplit(u).scheme, urlsplit(u).netloc) == (base.scheme, base.netloc)
        ),
        None,
    )
    if not link:
        raise DrawioError("draw.io MCP 未返回与 DRAWIO_BASE_URL 匹配的预览链接。")
    graph.set("data-preview-url", link)
    return ET.tostring(graph, encoding="unicode")
