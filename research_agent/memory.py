"""Persist only explicitly stated, durable user context; document text is never a source."""

import json
import re
from uuid import uuid4

from sqlalchemy import select

from research_agent.models import Memory, MemoryProvenance


def remember_explicit(sessions, user_id: str, user_text: str, items: list[dict]) -> int:
    saved = 0
    with sessions() as db:
        existing = db.scalars(select(Memory).where(Memory.user_id == user_id)).all()
        normalized = {re.sub(r"\s+", "", m.content).casefold() for m in existing}
        evidence_keys = {
            (kind, re.sub(r"\s+", "", evidence).casefold())
            for kind, evidence in db.execute(
                select(Memory.kind, MemoryProvenance.evidence)
                .join(MemoryProvenance, Memory.id == MemoryProvenance.memory_id)
                .where(Memory.user_id == user_id)
            )
        }
        for item in items[:3]:
            kind, content, evidence = (item.get(k, "") for k in ("kind", "content", "evidence"))
            if (
                kind not in {"preference", "project", "direction"}
                or not all(isinstance(v, str) for v in (content, evidence))
                or not 4 <= len(evidence) <= 1000
                or evidence not in user_text
                or not 1 <= len(content.strip()) <= 500
                or len(existing) + saved >= 30
                or re.search(
                    r"密码|密钥|身份证|住址|手机号|病史|我患|secret|api.?key|password",
                    content + evidence,
                    re.I,
                )
            ):
                continue
            fingerprint = re.sub(r"\s+", "", content).casefold()
            evidence_key = (kind, re.sub(r"\s+", "", evidence).casefold())
            if fingerprint in normalized or evidence_key in evidence_keys:
                continue
            row = Memory(user_id=user_id, kind=kind, content=content.strip())
            db.add(row)
            db.flush()
            db.add(MemoryProvenance(memory_id=row.id, source="automatic", evidence=evidence))
            normalized.add(fingerprint)
            evidence_keys.add(evidence_key)
            saved += 1
        db.commit()
    return saved


async def consolidate_memories(sessions, request):
    """Model suggests equivalent groups; only unchanged automatic rows may be removed."""
    from research_agent.agent.runtime import call_role

    with sessions() as db:
        rows = db.scalars(select(Memory).where(Memory.user_id == request.user_id)).all()
        snapshot = {m.id: {"id": m.id, "kind": m.kind, "content": m.content,
                         "automatic": db.get(MemoryProvenance, m.id) is not None} for m in rows}
    if len(snapshot) < 2:
        return
    raw = await call_role(request,
        '比较长期记忆，只合并含义完全相同的事实，不合并相似主题、不同项目、相反或更新的偏好。'
        '只输出JSON {"groups":[{"keep":"id","remove":["id"]}]}。'
        '有人工记录时保留人工记录；不得删除人工记录。不能改写内容，保留信息最完整的一条。',
        json.dumps(list(snapshot.values()), ensure_ascii=False), 2)
    groups = json.loads(raw).get("groups", [])
    if not isinstance(groups, list):
        return
    with sessions() as db:
        removed = set()
        for group in groups[:30]:
            if not isinstance(group, dict):
                continue
            keep = group.get("keep")
            candidates = group.get("remove", [])
            if keep not in snapshot or keep in removed or not isinstance(candidates, list):
                continue
            kept = db.get(Memory, keep)
            if not kept or kept.content != snapshot[keep]["content"]:
                continue
            for identifier in candidates:
                if not isinstance(identifier, str) or identifier == keep or identifier not in snapshot:
                    continue
                row = db.get(Memory, identifier)
                provenance = db.get(MemoryProvenance, identifier)
                if (not row or not provenance or row.user_id != request.user_id
                        or row.kind != kept.kind or row.content != snapshot[identifier]["content"]):
                    continue
                audit = request.settings.data_dir / "memory-audit" / request.user_id
                audit.mkdir(parents=True, exist_ok=True)
                (audit / f"{uuid4()}.json").write_text(json.dumps(
                    {"kept": snapshot[keep], "removed": snapshot[identifier], "evidence": provenance.evidence},
                    ensure_ascii=False), encoding="utf-8")
                db.delete(provenance)
                db.flush()
                db.delete(row)
                removed.add(identifier)
        db.commit()
