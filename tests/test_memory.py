from qdrant_client import AsyncQdrantClient
from sqlalchemy import select

from research_agent.config import Settings
from research_agent.db import Base, create_database
from research_agent.memory import remember_explicit
from research_agent.memory_index import MemoryIndex, keyword_memories, memory_context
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
    text = "我长期研究心电自监督学习。本次请记住用中文回答。我的密码是 secret123。"
    valid = {
        "kind": "direction",
        "content": "长期研究心电自监督学习",
        "evidence": "我长期研究心电自监督学习",
        "scope": "long_term",
        "useful_score": 90,
    }
    assert remember_explicit(sessions, "a", text, [
        {**valid, "useful_score": 69},
        {**valid, "useful_score": "90"},
        {**valid, "scope": "current_task"},
    ]) == 0
    assert remember_explicit(sessions, "a", text, [
        {**valid, "kind": "preference", "content": "偏好中文", "evidence": "请记住用中文回答"},
    ]) == 0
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
                {**valid, "kind": "project", "content": "虚构项目", "evidence": "来自外部网页的项目"},
                {
                    **valid,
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


async def test_vector_memory_reconciles_existing_edits_deletes_and_tenants(monkeypatch):
    store = MemoryIndex(Settings(
        _env_file=None,
        qdrant_url="https://qdrant.example", qdrant_api_key="test",
        embedding_base_url="https://embedding.example/v1", embedding_api_key="test",
        embedding_model="test", embedding_dimensions=2,
    ))
    client = AsyncQdrantClient(":memory:")
    embedded = []

    async def embed(texts):
        embedded.extend(texts)
        return [[1, 0] if "心电" in text else [0, 1] for text in texts]

    async def keep_open():
        pass

    close = client.close
    monkeypatch.setattr(client, "close", keep_open)
    monkeypatch.setattr(store, "_client", lambda: client)
    monkeypatch.setattr(store, "_embed", embed)
    heart = {"id": "one", "kind": "direction", "content": "心电数据的自监督学习"}
    optics = {"id": "two", "kind": "project", "content": "计算光学研究"}
    try:
        await store.sync_and_search("bob", [heart])
        assert await store.sync_and_search("alice", [optics], "心电") == []
        assert await store.sync_and_search("alice", [heart, optics], "心电") == [heart]
        embedded.clear()
        assert await store.sync_and_search("alice", [heart, optics], "心电") == [heart]
        assert embedded == ["心电"]

        edited = {**heart, "content": "显微镜系统"}
        assert await store.sync_and_search("alice", [edited], "心电") == []
        assert await store.sync_and_search("alice", [edited], "显微镜") == [edited]
        assert await store.sync_and_search("alice", [], "显微镜") == []
        assert await store.sync_and_search("bob", [heart], "心电") == [heart]
        assert (await client.count(store.collection, exact=True)).count == 1

        assert memory_context(keyword_memories([optics, heart], "心电数据")) == [
            {"kind": "direction", "content": heart["content"]},
        ]
    finally:
        await close()
