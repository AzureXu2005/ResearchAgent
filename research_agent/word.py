"""Word delivery policy and client for the local DOCX MCP server."""

import asyncio
import base64
import io
import re
import sys
import zipfile

DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
MAX_ARTIFACT_CHARS = 500_000

_FORMAT = (
    r"(?<![a-z0-9_])(?:microsoft\s+)?word(?![a-z0-9_])"
    r"|(?:\.|(?<![a-z0-9_-]))docx(?![a-z0-9_])"
)
_DELIVERY = re.compile(
    r"生成|创建|制作|导出|输出|下载|另存|保存|(?:写|要|需要)一[份个篇]|给我|发我|提供|交付|"
    r"(?:整理|转|做|写)(?:换)?成|格式\s*(?:为|用|选|是|[:：])|"
    r"\b(?:create|generate|export|download|convert|save|deliver|provide|send|give me|"
    r"i (?:need|want))\b",
    re.IGNORECASE,
)
_NON_REQUEST = re.compile(
    r"不要|不用|无需|不需要|不必|不生成|只在聊天|仅在聊天|"
    r"如何|怎么|怎样|(?:的|相关)(?:方法|流程|代码|教程)|"
    r"\b(?:how (?:to|do|can|would)|do not|don't|no need|without)\b",
    re.IGNORECASE,
)
_BARE_FORMAT = re.compile(
    rf"\s*(?:请用|要|需要)\s*(?:{_FORMAT})\s*(?:版|格式|文件|文档)?\s*(?:即可|就行)?\s*"
    rf"|\s*(?:{_FORMAT})\s*(?:版|格式)\s*(?:即可|就行)?\s*",
    re.IGNORECASE,
)


def word_requested(prompt: str) -> bool:
    """Use only the user's current message. Ignore quoted examples and code blocks."""
    plain = re.sub(r"(?ms)^\s*(?:```|~~~).*?(?:^\s*(?:```|~~~)[^\S\n]*$|\Z)", "", prompt)
    plain = re.sub(r"(?m)^\s*>[^\n]*", "", plain)
    plain = re.sub(
        r"“[^”\n]*”|「[^」\n]*」|\"[^\"\n]*\"",
        lambda match: "" if _DELIVERY.search(match[0]) else match[0],
        plain,
    )
    for clause in re.split(r"[。！？!?；;，,\n]", plain):
        if _NON_REQUEST.search(clause):
            continue
        if _BARE_FORMAT.fullmatch(clause):
            return True
        for target in re.finditer(_FORMAT, clause, re.IGNORECASE):
            before, after = clause[: target.start()], clause[target.end() :]
            if re.search(r"(?:以|用)\s*$", before) and re.match(
                r"\s*(?:文档|文件|格式)?(?:的形式)?\s*(?:输出|交付|提供|写一[份个篇])",
                after,
            ):
                return True
            if re.match(r"\s*(?:文档|文件)?\s*(?:中(?:的|所|包含|提到)|里|内的|的)", after):
                continue
            if _DELIVERY.search(before) and not re.search(
                r"(?:总结|分析|解读|翻译|读取).{0,8}(?:这|该|上传)"
                r"|(?:写|编写).{0,20}(?:脚本|代码).{0,8}(?:生成|导出|创建)"
                r"|\b(?:code|script)\b.*\b(?:generat|creat|export)",
                before,
                re.IGNORECASE,
            ):
                return True
    return False


def decode_docx(encoded: str) -> bytes:
    """Decode the text storage format and check that it is a Word package."""
    if len(encoded) > MAX_ARTIFACT_CHARS:
        raise ValueError("生成的 Word 文档过大。")
    try:
        data = base64.b64decode(encoded, validate=True)
        with zipfile.ZipFile(io.BytesIO(data)) as package:
            if {"[Content_Types].xml", "word/document.xml"} <= set(package.namelist()):
                return data
    except (ValueError, zipfile.BadZipFile):
        pass
    raise ValueError("Word 文档格式无效。")


async def export_word(markdown: str) -> str:
    """Run the exporter on demand, using the same Python environment as the API."""
    from agents.mcp import MCPServerStdio

    async with asyncio.timeout(25), MCPServerStdio(
        params={"command": sys.executable, "args": ["-m", "research_agent.docx_mcp"]},
        client_session_timeout_seconds=15,
    ) as server:
        result = await server.call_tool("export_docx", {"markdown": markdown})
    if result.is_error or not isinstance(result.structured_content, dict):
        raise ValueError("DOCX MCP 导出失败。")
    encoded = result.structured_content.get("document")
    if not isinstance(encoded, str):
        raise ValueError("DOCX MCP 未返回文档。")
    decode_docx(encoded)
    return encoded
