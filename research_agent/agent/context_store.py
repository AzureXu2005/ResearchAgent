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
from datetime import datetime, timezone
from pathlib import Path

NOTE_TYPES = {"fact", "conclusion", "source", "open_question", "constraint"}
MAX_NOTES = 300
MAX_FILE_CHARS = 400_000
MAX_LOADED_CHARS = 8000

_STOP_CHARS = set("的了是在和有与或及之乎者也不就都这那我有你他她它們什么怎么对把被让给为因所可以吗呢吧")
_ASCII_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-.]{1,63}")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def notes_path(workspace: Path) -> Path:
    return Path(workspace) / "context-notes.jsonl"


def _fingerprint(content: str) -> str:
    return re.sub(r"\s+", "", content).casefold()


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


def append_notes(workspace: Path, items: list[dict]) -> int:
    """Append validated notes, deduplicated by content fingerprint and capped."""
    existing = read_notes(workspace)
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
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)
    return added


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


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


async def select_notes(settings, notes: list[dict], prompt: str, budget_chars: int) -> list[dict]:
    """Rank notes by keyword overlap with the current question; optionally combine
    embedding similarity when an embedding service is configured."""
    if not notes:
        return []
    budget = max(0, min(budget_chars, MAX_LOADED_CHARS))
    prompt_terms = _terms(prompt)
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
                from research_agent.retrieval import KnowledgeStore

                vectors = await KnowledgeStore(settings)._embed(
                    [prompt] + [str(note.get("content", ""))[:800] for note in notes]
                )
            prompt_vector, note_vectors = vectors[0], vectors[1:]
            keyword_max = max(scores) if scores else 1.0
            scores = [
                0.5 * (score / max(keyword_max, 1.0)) + 0.5 * _cosine(prompt_vector, vector)
                for score, vector in zip(scores, note_vectors, strict=False)
            ]
        except Exception:
            pass  # Keyword ranking remains a working fallback.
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
        size = len(note["content"]) + 60
        if used + size > budget:
            continue
        selected.append(note)
        used += size
        if len(selected) >= 12:
            break
    return selected


async def load_relevant_notes(request, budget_chars: int) -> tuple[list[dict], str]:
    notes = read_notes(request.workspace)
    if not notes:
        return [], ""
    selected = await select_notes(request.settings, notes, request.prompt, budget_chars)
    if not selected:
        return [], f"（本会话已有 {len(notes)} 条历史上下文笔记，均与本轮问题无关）"
    summary = f"（从本会话 {len(notes)} 条历史上下文笔记中，按相关性加载了 {len(selected)} 条）"
    return selected, summary
