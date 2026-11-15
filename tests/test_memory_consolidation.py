import json
from types import SimpleNamespace

from sqlalchemy import select

from research_agent.config import Settings
from research_agent.db import Base, create_database
from research_agent.memory import consolidate_memories
from research_agent.models import Memory, MemoryProvenance, User


async def test_consolidation_preserves_manual_and_other_tenant(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'db'}", data_dir=tmp_path)
    engine, sessions = create_database(settings)
    Base.metadata.create_all(engine)
    with sessions() as db:
        db.add_all([User(id=u, email=f"{u}@example.com", name=u, password_hash="test") for u in ('a','b')])
        db.flush()
        db.add_all([Memory(id='manual',user_id='a',kind='direction',content='长期研究心电自监督'),
                    Memory(id='auto',user_id='a',kind='direction',content='心电自监督是我的长期方向'),
                    Memory(id='other',user_id='b',kind='direction',content='长期研究心电自监督')])
        db.flush()
        db.add(MemoryProvenance(memory_id='auto',source='automatic',evidence='原话'))
        db.commit()

    async def compare(*args):
        return json.dumps({'groups':[{'keep':'manual','remove':['auto','other','manual']}]})

    monkeypatch.setattr('research_agent.agent.runtime.call_role',compare)
    await consolidate_memories(sessions,SimpleNamespace(user_id='a',settings=settings))
    with sessions() as db:
        assert set(db.scalars(select(Memory.id))) == {'manual','other'}
    assert len(list((tmp_path / 'memory-audit' / 'a').glob('*.json'))) == 1
    engine.dispose()
