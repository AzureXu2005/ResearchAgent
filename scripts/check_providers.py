"""Small live integration check. Uses synthetic text, never prints credentials."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from research_agent.agent import AgentRequest, run_agent
from research_agent.config import Settings
from research_agent.documents import Chunk
from research_agent.providers.search import SearchProvider
from research_agent.retrieval import KnowledgeStore


async def main():
    settings = Settings()
    user_id, document_id = f"smoke-{uuid4()}", str(uuid4())
    store = KnowledgeStore(settings)

    async def model_check():
        async def knowledge(query):
            return []

        request = AgentRequest(
            user_id=user_id,
            conversation_id=str(uuid4()),
            prompt="这是集成测试。请计算 17 × 23，写出结果及一句验证说明。无需联网，无需提问。",
            history=[],
            summary="",
            memories=[],
            skills=[],
            documents=[],
            workspace=Path("tmp/provider-check"),
            settings=settings,
            knowledge_search=knowledge,
        )
        events = [event async for event in run_agent(request)]
        error = next((e["message"] for e in events if e["type"] == "error"), None)
        answers = "".join(e["text"] for e in events if e["type"] == "delta")
        print(
            json.dumps(
                {
                    "check": "model_workflow",
                    "ok": not error and "391" in answers,
                    "stages": [e["name"] for e in events if e["type"] == "step_start"],
                    "error": error,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    async def search_check():
        provider = SearchProvider(settings)
        for name, operation in [
            ("deepseek_search", lambda: provider.search('"Attention Is All You Need"', 2)),
            ("deepseek_fetch", lambda: provider.fetch("https://arxiv.org/abs/1706.03762")),
            ("arxiv", lambda: provider.arxiv("ti:Attention AND ti:Need", 2)),
        ]:
            try:
                result = await operation()
                print(
                    json.dumps(
                        {
                            "check": name,
                            "ok": bool(result),
                            "count_or_chars": len(result)
                            if isinstance(result, list)
                            else len(result.get("text", "")),
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:
                print(
                    json.dumps({"check": name, "ok": False, "error_type": type(exc).__name__}),
                    flush=True,
                )

    async def knowledge_check():
        try:
            await store.upsert(
                user_id,
                document_id,
                "integration-test.txt",
                [
                    Chunk(
                        "Synthetic integration test: ECG self-supervised representation learning.",
                        1,
                        0,
                    ),
                ],
            )
            hits = await store.search(user_id, "ECG self-supervised learning", limit=2)
            other = await store.search(f"different-{user_id}", "ECG", limit=2)
            print(
                json.dumps(
                    {
                        "check": "qdrant_roundtrip",
                        "ok": bool(hits) and not other,
                        "own_hits": len(hits),
                        "other_user_hits": len(other),
                    }
                ),
                flush=True,
            )
        except Exception as exc:
            message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            print(
                json.dumps(
                    {"check": "qdrant_roundtrip", "ok": False, "error": message}, ensure_ascii=False
                ),
                flush=True,
            )
        finally:
            try:
                await store.delete(user_id, document_id)
                print('{"check":"test_vector_cleanup","ok":true}', flush=True)
            except Exception as exc:
                print(
                    json.dumps(
                        {
                            "check": "test_vector_cleanup",
                            "ok": False,
                            "error_type": type(exc).__name__,
                            "user_id": user_id,
                            "document_id": document_id,
                        }
                    ),
                    flush=True,
                )

    async with asyncio.timeout(240):
        await asyncio.gather(model_check(), search_check(), knowledge_check())


if __name__ == "__main__":
    asyncio.run(main())
