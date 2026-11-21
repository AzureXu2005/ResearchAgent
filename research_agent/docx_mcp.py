"""Local stdio MCP server. The only tool renders an in-memory Word document."""

import base64
import io
import re
from typing import Annotated

from docx import Document
from mcp.server.mcpserver import MCPServer
from pydantic import Field

mcp = MCPServer("research-agent-docx")
_INLINE = re.compile(r"(\*\*([^*]+)\*\*)|(`([^`]+)`)|\[([^\]]+)\]\(([^)]+)\)")
_TABLE_SEPARATOR = re.compile(r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*")


def _write_text(paragraph, text):
    cursor = 0
    for match in _INLINE.finditer(text):
        paragraph.add_run(text[cursor : match.start()])
        if match[2] is not None:
            paragraph.add_run(match[2]).bold = True
        elif match[4] is not None:
            paragraph.add_run(match[4]).font.name = "Consolas"
        else:
            paragraph.add_run(f"{match[5]} ({match[6]})")
        cursor = match.end()
    paragraph.add_run(text[cursor:])


def _table_cells(line):
    return [value.strip() for value in line.strip().strip("|").split("|")]


@mcp.tool()
def export_docx(
    markdown: Annotated[
        str, Field(min_length=1, max_length=200_000, description="已完成的 Markdown 正文。")
    ],
) -> dict[str, str]:
    """Render the supplied answer as a base64-encoded .docx without writing to disk."""
    document = Document()
    lines = iter(markdown.splitlines())
    line = next(lines, None)
    fence = ""
    while line is not None:
        text = line.strip()
        following = next(lines, None)
        if fence:
            if text.startswith(fence):
                fence = ""
            else:
                document.add_paragraph().add_run(line).font.name = "Consolas"
        elif text.startswith(("```", "~~~")):
            fence = text[:3]
        elif heading := re.fullmatch(r"(#{1,6})\s+(.+)", text):
            _write_text(document.add_heading(level=len(heading[1])), heading[2])
        elif following and _TABLE_SEPARATOR.fullmatch(following) and "|" in text:
            columns = _table_cells(text)
            table = document.add_table(rows=1, cols=len(columns), style="Table Grid")
            for cell, value in zip(table.rows[0].cells, columns, strict=True):
                cell.paragraphs[0].add_run(value).bold = True
            following = next(lines, None)
            while following is not None and len(values := _table_cells(following)) == len(columns):
                for cell, value in zip(table.add_row().cells, values, strict=True):
                    _write_text(cell.paragraphs[0], value)
                following = next(lines, None)
        elif bullet := re.fullmatch(r"[-+*]\s+(.+)", text):
            _write_text(document.add_paragraph(style="List Bullet"), bullet[1])
        elif text:
            _write_text(document.add_paragraph(), text)
        line = following

    buffer = io.BytesIO()
    document.save(buffer)
    return {"document": base64.b64encode(buffer.getvalue()).decode("ascii")}


if __name__ == "__main__":
    mcp.run()
