"""Text extraction and citation-preserving, paragraph-aware document chunking."""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

MAX_PAGES = 500
MAX_TEXT_CHARS = 5_000_000


@dataclass(frozen=True)
class Page:
    text: str
    number: int
    warning: str = ""


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int
    index: int
    section: str = ""


def extract_document(data: bytes, filename: str) -> list[Page]:
    """Extract selectable PDF text or UTF-8 text without executing embedded content.

    PDF pages remain separate to make citations stable. This is deliberately not OCR:
    image-only documents fail explicitly rather than silently producing an empty index.
    """
    if not data:
        raise ValueError("文档为空。")
    suffix = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
    if suffix in {".md", ".txt", ".markdown"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("文本文件必须使用 UTF-8 编码。") from exc
        if "\x00" in text:
            raise ValueError("文件包含二进制内容，不能按文本读取。")
        pages = [Page(text.replace("\r\n", "\n").replace("\r", "\n"), 1)]
    elif suffix == ".pdf":
        import pymupdf

        if not data.lstrip().startswith(b"%PDF-"):
            raise ValueError("文件内容不是有效的 PDF。")
        try:
            with pymupdf.open(stream=data, filetype="pdf") as document:
                if document.needs_pass:
                    raise ValueError("PDF 已加密，请上传解除密码保护的版本。")
                if document.page_count > MAX_PAGES:
                    raise ValueError(f"单个 PDF 最多支持 {MAX_PAGES} 页，请拆分后上传。")
                pages = []
                total = 0
                for index, pdf_page in enumerate(document):
                    text = pdf_page.get_text("text", sort=True).replace("\x00", "")
                    total += len(text)
                    if total > MAX_TEXT_CHARS:
                        raise ValueError("文档提取文本过长，请拆分后上传。")
                    warning = "本页没有可提取文本，可能需要 OCR。" if not text.strip() else ""
                    pages.append(Page(text, index + 1, warning))
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise ValueError("PDF 无法解析，文件可能已损坏。") from exc
    else:
        raise ValueError("支持 PDF、Markdown 和 UTF-8 TXT 文件。")
    if sum(len(page.text) for page in pages) > MAX_TEXT_CHARS:
        raise ValueError("文档提取文本过长，请拆分后上传。")
    if not any(page.text.strip() for page in pages):
        raise ValueError("文档没有可提取文本；扫描版 PDF 请先进行 OCR 后再上传。")
    return pages


def _boundary(text: str, start: int, end: int) -> int:
    """Prefer paragraph, line, or sentence boundaries in the last 40% of a window."""
    floor = start + int((end - start) * 0.6)
    for separator in ("\n\n", "\n", "。", ". ", "；", "; ", " "):
        found = text.rfind(separator, floor, end)
        if found >= floor:
            return found + len(separator)
    return end


def chunk_pages(pages: list[Page], max_chars: int = 1600, overlap: int = 200) -> list[Chunk]:
    """Split each page with bounded overlap; never discard unbroken long paragraphs.

    Character-based bounds also handle Chinese without relying on whitespace tokens.
    Markdown headings are copied into metadata, not duplicated into the source text.
    """
    if max_chars < 100 or overlap < 0 or overlap >= max_chars // 2:
        raise ValueError("分块大小至少为 100，重叠长度必须小于分块大小的一半。")
    chunks: list[Chunk] = []
    section = ""
    for page in pages:
        text = page.text
        headings = list(re.finditer(r"(?m)^#{1,6}\s+([^\n]+)", text))
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                end = _boundary(text, start, end)
            for heading in headings:
                if heading.start() <= start:
                    section = heading.group(1).strip()
            value = text[start:end].strip()
            if value:
                chunks.append(Chunk(value, page.number, len(chunks), section))
            if end == len(text):
                break
            start = max(start + 1, end - overlap)
        if headings:
            section = headings[-1].group(1).strip()
    return chunks
