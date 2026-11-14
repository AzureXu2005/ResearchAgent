"""Persist only explicitly stated, durable user context; document text is never a source."""

import re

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
