"""Idempotent local repairs, constrained to the configured upload directory."""

from pathlib import Path

from sqlalchemy import select

from research_agent.models import Document


def restore_upload_extensions(settings, sessions) -> int:
    root = (settings.data_dir / "uploads").resolve()
    changed = 0
    with sessions() as db:
        for doc in db.scalars(select(Document)):
            source = Path(doc.path).resolve()
            suffix = Path(doc.name).suffix.lower()
            if (
                source.suffix
                or not source.is_relative_to(root)
                or suffix not in {".pdf", ".md", ".markdown", ".txt"}
            ):
                continue
            target = source.with_suffix(suffix)
            if source.exists() and target.exists():
                continue  # Never overwrite an existing file.
            moved = source.is_file()
            if moved:
                source.rename(target)
            if not target.is_file():
                continue
            try:
                doc.path = str(target)
                db.commit()
            except Exception:
                db.rollback()
                if moved and not source.exists():
                    target.rename(source)
                raise
            changed += 1
    return changed
