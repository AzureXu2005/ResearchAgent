"""Check draw.io MCP with a small synthetic diagram and the deployed .env."""

import asyncio

from research_agent.config import Settings
from research_agent.drawio import DrawioError, create_drawio


async def main() -> None:
    spec = {
        "title": "ResearchAgent MCP check",
        "nodes": [{"id": "check", "label": "MCP check", "stage": 0, "lane": 0}],
        "edges": [],
    }
    try:
        await create_drawio(Settings(), spec)
    except DrawioError as exc:
        raise SystemExit(f"draw.io MCP 检查失败：{exc}") from None
    print("draw.io MCP 正常：已完成 stdio 调用并取得预览链接。")


if __name__ == "__main__":
    asyncio.run(main())
