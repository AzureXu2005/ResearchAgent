
"""
通过本地部署的官方 draw.io MCP 工具服务器，
将结构化图数据转换为 draw.io XML，并获取预览链接。
"""

import os
import re
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

# OpenAI Agents SDK 提供的 MCP 标准输入输出客户端
from agents.mcp import MCPServerStdio

# 项目内部的图表渲染/校验函数
from research_agent.diagrams import render_diagram


async def create_drawio(settings, spec):
    """
    根据图表描述生成 draw.io XML，并通过 MCP 获取预览链接。

    Args:
        settings:
            项目配置对象，至少包含：
            - drawio_mcp_entry: MCP 服务的 JS 入口文件
            - drawio_base_url: draw.io 服务的基础 URL

        spec:
            图表结构化描述，例如：
            {
                "title": "Research Agent",
                "nodes": [
                    {
                        "id": "a",
                        "label": "用户输入",
                        "stage": 0,
                        "lane": 0
                    },
                    {
                        "id": "b",
                        "label": "Supervisor",
                        "stage": 1,
                        "lane": 0
                    }
                ],
                "edges": [
                    {"source": "a", "target": "b"}
                ]
            }

    Returns:
        str: 包含预览 URL 元数据的 draw.io XML 字符串。
    """

    # ========== 1. 校验图表数据 ==========

    # 复用项目已有的图表校验逻辑
    # 虽然 render_diagram() 可能生成 SVG，
    # 但这里不会使用 SVG 作为最终输出
    # 它主要承担节点、边、布局等验证工作
    render_diagram(
        spec["title"],
        spec["nodes"],
        spec.get("edges", [])
    )

    # 获取 MCP 服务入口文件的路径
    entry = Path(settings.drawio_mcp_entry)

    # 检查是否配置了 MCP 服务入口
    # 以及该文件是否真实存在
    if not settings.drawio_mcp_entry or not entry.is_file():
        raise ValueError(
            "自托管 draw.io MCP 尚未配置 DRAWIO_MCP_ENTRY；"
            "未回退到旧 SVG 工具。"
        )

    # ========== 2. 创建 draw.io XML ==========

    # 创建 draw.io 图表的根元素
    graph = ET.Element("mxGraphModel")

    # 创建图结构的根容器
    root = ET.SubElement(graph, "root")

    # draw.io 需要的默认根节点
    ET.SubElement(
        root,
        "mxCell",
        id="0"
    )

    # 默认图层节点，parent="0" 表示属于根节点
    ET.SubElement(
        root,
        "mxCell",
        id="1",
        parent="0"
    )

    # ========== 3. 将 Nodes 转换为 XML 顶点 ==========

    for index, node in enumerate(spec["nodes"]):

        # 兼容字符串形式的节点
        # 例如：["用户输入", "Agent", "输出"]
        #
        # 自动转换成标准节点字典
        if isinstance(node, str):
            node = {
                "id": str(index),
                "label": node,
                "stage": index,
                "lane": 0
            }

        # 创建一个 draw.io 节点
        cell = ET.SubElement(
            root,
            "mxCell",

            # 添加 n- 前缀，防止与默认 ID 冲突
            id="n-" + node["id"],

            # 将节点添加到默认图层
            parent="1",

            # vertex=1 表示这是图形节点，而不是连线
            vertex="1",

            # 图形显示的文字
            # label 是主标题，detail 是补充信息
            value=node["label"] + "\n" + node.get("detail", ""),

            # draw.io 图形样式
            style=(
                "rounded=1;"             # 圆角矩形
                "whiteSpace=wrap;"        # 允许文字换行
                "html=0;"                 # 不按 HTML 解析
                "fillColor=#eaf0ff;"      # 浅蓝色背景
                "strokeColor=#3269df;"    # 蓝色边框
            )
        )

        # 为节点设置坐标与尺寸
        ET.SubElement(
            cell,
            "mxGeometry",

            # stage 表示流程阶段，控制水平方向
            # stage 每增加 1，向右移动 340
            x=str(60 + node["stage"] * 340),

            # lane 表示泳道，控制垂直方向
            # lane 每增加 1，向下移动 200
            y=str(60 + node["lane"] * 200),

            # 节点的固定宽高
            width="240",
            height="120",

            # XML 属性名 "as" 是 Python 关键字
            # 因此通过 attrib 字典设置
            attrib={"as": "geometry"}
        )

    # ========== 4. 将 Edges 转换为 XML 连线 ==========

    for i, edge in enumerate(spec.get("edges", [])):

        # 兼容列表形式的边
        # 例如：["a", "b"]
        #
        # 转换为标准形式：
        # {"source": "a", "target": "b"}
        if isinstance(edge, list):
            edge = {
                "source": str(edge[0]),
                "target": str(edge[1])
            }

        # 创建 draw.io 连线
        cell = ET.SubElement(
            root,
            "mxCell",

            # 为每条边分配唯一 ID
            id=f"e-{i}",

            # 连线属于默认图层
            parent="1",

            # edge=1 表示这是连线
            edge="1",

            # 连线起点和终点，引用之前定义的节点 ID
            source="n-" + edge["source"],
            target="n-" + edge["target"],

            # 连线上的显示文字，可为空
            value=edge.get("label", ""),

            # 连线样式
            style=(
                "edgeStyle=orthogonalEdgeStyle;"  # 正交折线
                "rounded=1;"                    # 拐角圆滑
                "html=0;"                       # 不解析 HTML
                "endArrow=block;"               # 终点为实心箭头
            )
            + (
                "dashed=1;"
                if edge.get("style") == "dashed"
                else ""
            )
        )

        # 连线的几何信息
        # relative=1 表示相对坐标
        ET.SubElement(
            cell,
            "mxGeometry",
            relative="1",
            attrib={"as": "geometry"}
        )

    # 将 XML 元素树序列化为字符串
    xml = ET.tostring(graph, encoding="unicode")

    # ========== 5. 配置 MCP 进程运行环境 ==========

    # 创建一个最小化的环境变量字典
    # 只继承必要的系统环境变量
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {
            "PATH",
            "SystemRoot",
            "TEMP",
            "TMP",
            "HOME",
            "USERPROFILE"
        }
    }

    # 设置 draw.io MCP 服务需要的环境变量
    env.update(
        # 禁止自动打开本地浏览器
        DRAWIO_BROWSER="off",

        # 指定自托管 draw.io 服务地址
        DRAWIO_BASE_URL=settings.drawio_base_url,

        # 禁止图标服务
        DRAWIO_ICON_SERVICE_URL="off"
    )

    # ========== 6. 启动 MCP 服务并调用工具 ==========

    # 通过 stdio（标准输入/输出）与 MCP 服务通信
    async with MCPServerStdio(
        params={
            # 使用 Node.js 运行 MCP 服务
            "command": "node",

            # MCP 服务的入口 JS 文件
            "args": [str(entry.resolve())],

            # 传递上面配置的环境变量
            "env": env
        },

        # MCP 客户端会话超时设置
        client_session_timeout_seconds=45

    ) as server:

        # 调用 MCP 服务注册的工具
        result = await server.call_tool(
            "open_drawio_xml",

            # content：提交的 draw.io XML
            # lightbox：请求预览模式
            {
                "content": xml,
                "lightbox": True
            }
        )

    # ========== 7. 检查工具执行结果 ==========

    # MCP 服务返回错误时抛出异常
    if result.is_error:
        raise ValueError(
            "draw.io MCP 未能生成图，请检查服务日志。"
        )

    # 将 MCP 返回的文本内容合并
    # result.content 可能包含多个内容对象
    text = "\n".join(
        getattr(item, "text", "")
        for item in result.content
    )

    # 使用正则表达式提取响应中的 HTTP/HTTPS URL
    links = re.findall(
        r'https?://[^\s<>"\)]+',
        text
    )

    # 只接受域名和端口与配置服务一致的 URL
    link = next(
        (
            u for u in links
            if urlsplit(u).netloc
            == urlsplit(settings.drawio_base_url).netloc
        ),
        None
    )

    # 如果没有找到符合要求的 URL，则报错
    if not link:
        raise ValueError(
            "draw.io MCP 没有返回可验证的预览链接。"
        )

    # 将预览链接写入 XML 根元素的自定义属性
    graph.set("data-preview-url", link)

    # 返回最终的 XML 字符串
    return ET.tostring(graph, encoding="unicode")
