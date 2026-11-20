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
    """
    在指定文本窗口中寻找合适的切分位置。

    优先在窗口后 40% 的区域寻找段落、换行或句子边界，
    避免在句子中间直接截断文本。

    Args:
        text: 完整文本
        start: 当前分块的起始字符索引（包含）
        end: 当前分块预期的结束字符索引（不包含）

    Returns:
        int: 最终的切分位置
    """

    # 计算搜索起点：当前窗口长度的 60% 处
    # 例如 start=0, end=1600，则 floor=960
    # 只在 [960, 1600) 范围内寻找合适的分隔符
    floor = start + int((end - start) * 0.6)

    # 按优先级依次寻找分隔符
    # 优先级：段落 > 换行 > 中文句号 > 英文句号 >
    #        中文分号 > 英文分号 > 空格
    for separator in ("\n\n", "\n", "。", ". ", "；", "; ", " "):

        # 从右向左搜索分隔符
        # 只搜索 [floor, end) 区间
        # 返回最后一次出现的位置，未找到则返回 -1
        found = text.rfind(separator, floor, end)

        if found >= floor:
            # 在分隔符之后切分
            # 例如找到 "。"，则将句号包含在当前 Chunk 中
            return found + len(separator)

    # 如果没有找到任何合适的分隔符
    # 就直接使用原本的结束位置（硬切分）
    return end


def chunk_pages(
    pages: list[Page],
    max_chars: int = 1600,
    overlap: int = 200
) -> list[Chunk]:
    """
    将文档的每一页切分成多个 Chunk。

    特点：
    1. 每个 Chunk 的最大长度通常不超过 max_chars
    2. 相邻 Chunk 之间保留一定长度的重叠内容
    3. 尽量在段落或句子边界切分
    4. 不丢弃没有分隔符的长段落
    5. 记录 Chunk 所属的页码、序号和章节标题
    6. 每页独立分块，不跨页合并

    Args:
        pages: 文档页面列表，每个 Page 包含 text 和 number
        max_chars: 每个 Chunk 的最大字符数，默认 1600
        overlap: 相邻 Chunk 的目标重叠字符数，默认 200

    Returns:
        list[Chunk]: 分块后的 Chunk 列表
    """

    # 检查参数是否合法
    # 1. 分块长度不能小于 100
    # 2. 重叠长度不能为负数
    # 3. 重叠长度必须小于分块长度的一半
    if max_chars < 100 or overlap < 0 or overlap >= max_chars // 2:
        raise ValueError(
            "分块大小至少为 100，重叠长度必须小于分块大小的一半。"
        )

    # 存储最终生成的所有 Chunk
    chunks: list[Chunk] = []

    # 当前章节标题
    # 定义在页面循环外，可以跨页保留章节信息
    section = ""

    # 逐页处理文档
    for page in pages:

        # 获取当前页的文本
        text = page.text

        # 使用正则表达式提取 Markdown 标题
        # (?m)：多行匹配模式
        # ^#{1,6}：匹配行首的 1~6 个 #
        # \s+：匹配标题标记后的空白
        # ([^\n]+)：提取标题文本，不包含换行符
        #
        # 例如：
        # ## 心电图诊断方法
        # 提取标题：心电图诊断方法
        headings = list(
            re.finditer(r"(?m)^#{1,6}\s+([^\n]+)", text)
        )

        # 当前页面的切分起始位置
        start = 0

        # 只要还有未处理的文本，就继续切分
        while start < len(text):

            # 计算当前 Chunk 的预期结束位置
            # 不允许超过当前页的文本总长度
            end = min(start + max_chars, len(text))

            # 如果当前 Chunk 不是页面最后一个 Chunk
            # 则寻找合适的语义边界
            if end < len(text):
                end = _boundary(text, start, end)

            # 查找当前 Chunk 起点之前最近的 Markdown 标题
            # 将其作为当前 Chunk 的章节信息
            for heading in headings:
                if heading.start() <= start:
                    section = heading.group(1).strip()

            # 提取当前 Chunk 的文本
            # strip() 去掉首尾空白符和换行符
            value = text[start:end].strip()

            # 如果分块文本非空，则创建 Chunk
            if value:
                chunks.append(
                    Chunk(
                        value,         # Chunk 的文本内容
                        page.number,   # 所属文档页码
                        len(chunks),   # 全局 Chunk 序号，从 0 开始
                        section        # 当前章节标题
                    )
                )

            # 如果已经处理到当前页末尾
            # 则结束当前页面的切分
            if end == len(text):
                break

            # 计算下一个 Chunk 的起始位置
            #
            # end - overlap：
            #   回退 overlap 个字符，保留上下文重叠
            #
            # start + 1：
            #   保证起点至少前进 1 个字符，防止死循环
            #
            # 例如：
            # 当前 Chunk 为 [0, 1500)
            # overlap = 200
            # 下一 Chunk 从 1300 开始
            start = max(start + 1, end - overlap)

        # 当前页处理完成后
        # 保存本页最后一个标题
        # 以便下一页继承章节信息
        if headings:
            section = headings[-1].group(1).strip()

    # 返回所有页面切分得到的 Chunk
    return chunks
