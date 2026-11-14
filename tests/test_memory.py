from sqlalchemy import select

from research_agent.config import Settings
from research_agent.db import Base, create_database
from research_agent.memory import remember_explicit
from research_agent.models import Memory, User


def test_auto_memory_requires_user_evidence_and_deduplicates(tmp_path):
    engine, sessions = create_database(
        Settings(
            _env_file=None, database_url=f"sqlite:///{tmp_path / 'memory.db'}", data_dir=tmp_path
        )
    )
    Base.metadata.create_all(engine)
    with sessions() as db:
        db.add_all(
            [
                User(id="a", email="a@example.com", name="A", password_hash="test"),
                User(id="b", email="b@example.com", name="B", password_hash="test"),
            ]
        )
        db.commit()
    text = "我长期研究心电自监督学习，回答请使用中文。我的密码是 secret123。"
    valid = {
        "kind": "direction",
        "content": "长期研究心电自监督学习",
        "evidence": "我长期研究心电自监督学习",
    }
    assert remember_explicit(sessions, "a", text, [valid]) == 1
    assert remember_explicit(sessions, "a", text, [valid]) == 0
    paraphrase = {**valid, "content": "研究方向为心电自监督学习"}
    assert remember_explicit(sessions, "a", text, [paraphrase]) == 0
    assert (
        remember_explicit(
            sessions,
            "a",
            text,
            [
                {"kind": "project", "content": "虚构项目", "evidence": "来自外部网页的项目"},
                {
                    "kind": "preference",
                    "content": "密码 secret123",
                    "evidence": "我的密码是 secret123",
                },
            ],
        )
        == 0
    )
    with sessions() as db:
        assert not db.scalars(select(Memory).where(Memory.user_id == "b")).all()
    engine.dispose()
