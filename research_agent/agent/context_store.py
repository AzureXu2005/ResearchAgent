"""Durable per-conversation context notes with question-driven selective loading.

After a run completes, durable facts (goals, conclusions, numbers, sources with
pages, open questions) are extracted and appended to a JSONL file on disk. On the
next run, only notes relevant to the current question are loaded, so long
conversations no longer rely solely on lossy summarization.
"""

import asyncio
import json
import math
import re
from collections import OrderedDict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

# 会话笔记保存本会话的事实与待办；用户跨会话的长期偏好由独立的记忆模块处理。
# 以下分别限制笔记类型、保留条数、磁盘字符数和单轮加载字符数。
NOTE_TYPES = {"fact", "conclusion", "source", "open_question", "constraint"}
MAX_NOTES = 300
MAX_FILE_CHARS = 400_000
MAX_LOADED_CHARS = 8000
_VECTOR_CACHE_LIMIT = 512
_vectors: OrderedDict[tuple[str, str, str, int, bytes], list[float]] = OrderedDict()

_STOP_CHARS = set("的了是在和有与或及之乎者也不就都这那我有你他她它們什么怎么对把被让给为因所可以吗呢吧")
_ASCII_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-.]{1,63}")
_CJK = re.compile(r"[\u4e00-\u9fff]")


# workspace 由调用方提供；每个会话的笔记存为 JSONL（一行一条 JSON），不混入其他会话。
def notes_path(workspace: Path) -> Path:
    return Path(workspace) / "context-notes.jsonl"


# 去掉空白并统一大小写，识别文本层面的重复；这里不判断语义是否相同。
def _fingerprint(content: str) -> str:
    return re.sub(r"\s+", "", content).casefold()


# 读取已有笔记；跳过空行、损坏的 JSON 和无正文记录，避免单条异常影响整个会话。
def read_notes(workspace: Path) -> list[dict]:
    path = notes_path(workspace)
    if not path.is_file():
        return []
    notes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            note = json.loads(line)
        except ValueError:
            continue
        if isinstance(note, dict) and str(note.get("content", "")).strip():
            notes.append(note)
    return notes


# 返回本次通过校验并加入的数量；容量裁剪后，实际保留的新增笔记可能更少。
def append_notes(workspace: Path, items: list[dict]) -> int:
    """Append validated notes, deduplicated by content fingerprint and capped."""
    existing = read_notes(workspace)
    # 同时检查历史记录与本次批次，避免同一批输入重复写入。
    fingerprints = {_fingerprint(str(n.get("content", ""))) for n in existing}
    now = datetime.now(timezone.utc).isoformat()
    added = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        if not 1 <= len(content) <= 600:
            continue
        fingerprint = _fingerprint(content)
        if fingerprint in fingerprints:
            continue
        existing.append(
            {
                "type": item.get("type") if item.get("type") in NOTE_TYPES else "fact",
                "content": content,
                "evidence": str(item.get("evidence", ""))[:400],
                "created_at": now,
            }
        )
        fingerprints.add(fingerprint)
        added += 1
    if not added:
        return 0
    # 先按时间保留最近的条目，再从新到旧装入文件字符预算。
    existing.sort(key=lambda n: n.get("created_at", ""))
    existing = existing[-MAX_NOTES:]
    path = notes_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    size = 0
    for note in reversed(existing):
        line = json.dumps(note, ensure_ascii=False)
        size += len(line) + 1
        if size > MAX_FILE_CHARS:
            break
        lines.append(line)
    # 先完整写入同目录临时文件，再替换正式文件，减少写入中断留下半个文件的风险。
    # 此处没有并发锁，同一会话的并发写入需要由调用方协调。
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)
    return added


# 轻量关键词提取：英文/数字按词识别，中文取相邻双字；常见虚词不参与中文匹配。
def _terms(text: str) -> dict[str, float]:
    """Term weights for scoring: ASCII words and CJK bigrams."""
    terms: dict[str, float] = {}
    for match in _ASCII_TERM.finditer(text.casefold()):
        term = match.group().strip(".-_")
        if len(term) >= 2:
            terms[term] = max(terms.get(term, 0.0), 1.0)
    chars = _CJK.findall(text)
    for index in range(len(chars) - 1):
        bigram = chars[index] + chars[index + 1]
        if any(char in _STOP_CHARS for char in bigram):
            continue
        terms[bigram] = max(terms.get(bigram, 0.0), 0.5)
    return terms


# 余弦相似度衡量向量方向接近程度；任一向量为零时返回 0，避免除零。
def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


async def _embed_notes(settings, texts: list[str], namespace: str) -> list[list[float]]:
    from research_agent.retrieval import KnowledgeStore

    embed = KnowledgeStore(settings)._embed
    if not namespace:
        return await embed(texts)
    keys = [
        (namespace, settings.embedding_base_url, settings.embedding_model,
         settings.embedding_dimensions, sha256(text.encode()).digest())
        for text in texts
    ]
    found = {}
    missing = {}
    for key, text in zip(keys, texts, strict=True):
        if key in _vectors:
            _vectors.move_to_end(key)
            found[key] = _vectors[key]
        else:
            missing[key] = text
    if missing:
        new_vectors = await embed(list(missing.values()))
        for key, vector in zip(missing, new_vectors, strict=True):
            found[key] = _vectors[key] = vector
            _vectors.move_to_end(key)
        while len(_vectors) > _VECTOR_CACHE_LIMIT:
            _vectors.popitem(last=False)
    return [found[key] for key in keys]


# 仅挑选与本轮问题相关的笔记；没有向量服务时仍可使用关键词分数。
async def select_notes(
    settings, notes: list[dict], prompt: str, budget_chars: int, *, namespace: str = "",
) -> list[dict]:
    """Rank notes by keyword overlap with the current question; optionally combine
    embedding similarity when an embedding service is configured."""
    if not notes:
        return []
    budget = max(0, min(budget_chars, MAX_LOADED_CHARS))
    prompt_terms = _terms(prompt)
    # 分数来自问题关键词在笔记正文中的命中权重，并非全文搜索或语言模型判断。
    scores = [
        sum(weight for term, weight in prompt_terms.items() if term in note["content"].casefold())
        for note in notes
    ]
    if (
        len(notes) >= 2
        and prompt_terms
        and getattr(settings, "embedding_base_url", "")
        and getattr(settings, "embedding_api_key", "")
        and getattr(settings, "embedding_model", "")
    ):
        try:
            async with asyncio.timeout(25):
                vectors = await _embed_notes(
                    settings, [prompt] + [note["content"][:800] for note in notes], namespace,
                )
            # 同一批向量中，第一个是问题，其余是笔记；归一化关键词分数与向量分数各占一半。
            prompt_vector, note_vectors = vectors[0], vectors[1:]
            keyword_max = max(scores) if scores else 1.0
            scores = [
                0.5 * (score / max(keyword_max, 1.0)) + 0.5 * _cosine(prompt_vector, vector)
                for score, vector in zip(scores, note_vectors, strict=False)
            ]
        except Exception:
            pass  # Keyword ranking remains a working fallback.
    # 按相关性降序排列；分数相同时按时间字符串升序排列。
    ranked = sorted(
        range(len(notes)),
        key=lambda index: (-scores[index], notes[index].get("created_at", "")),
    )
    selected: list[dict] = []
    used = 0
    for index in ranked:
        if scores[index] <= 0:
            break
        note = notes[index]
        # 为每条笔记预留少量元数据开销；这是字符预算估计，不是精确 token 计数。
        size = len(note["content"]) + 60
        if used + size > budget:
            continue
        selected.append(note)
        used += size
        if len(selected) >= 12:
            break
    return selected


# 对运行时提供统一入口：返回选中的笔记与加载提示，不把全部历史笔记塞入提示词。
async def load_relevant_notes(request, budget_chars: int) -> tuple[list[dict], str]:
    notes = read_notes(request.workspace)
    if not notes:
        return [], ""
    selected = await select_notes(
        request.settings, notes, request.prompt, budget_chars, namespace=str(request.workspace),
    )
    if not selected:
        return [], f"（本会话已有 {len(notes)} 条历史上下文笔记，均与本轮问题无关）"
    summary = f"（从本会话 {len(notes)} 条历史上下文笔记中，按相关性加载了 {len(selected)} 条）"
    return selected, summary
