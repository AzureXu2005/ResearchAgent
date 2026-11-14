from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from qdrant_client import AsyncQdrantClient, models

from research_agent.config import Settings
from research_agent.documents import Chunk
from research_agent.retrieval import KnowledgeStore, _retry, _tenant_filter


def configured_settings(**overrides):
    return Settings(
        _env_file=None,
        qdrant_url="https://cluster.example",
        qdrant_api_key="test",
        embedding_base_url="https://embedding.example/v1",
        embedding_api_key="test",
        embedding_model="embedding-model",
        embedding_dimensions=2,
        **overrides,
    )


def fake_client():
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=models.VectorParams(size=2, distance=models.Distance.COSINE)
            )
        ),
        payload_schema={"user_id": {}, "document_id": {}, "embedding_model": {}, "ready": {}},
    )
    return client


def payload(user="alice", ready=True):
    return {
        "user_id": user,
        "document_id": "doc",
        "name": "paper.pdf",
        "page": 2,
        "text": "Evidence",
        "embedding_model": "embedding-model",
        "ready": ready,
    }


async def test_search_enforces_tenant_and_excludes_foreign_payloads():
    store = KnowledgeStore(configured_settings())
    client = fake_client()
    client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(payload=payload(), score=0.9),
            SimpleNamespace(payload=payload("bob"), score=0.99),
            SimpleNamespace(payload=payload(ready=False), score=0.99),
        ]
    )
    with (
        patch.object(store, "_client", return_value=client),
        patch.object(store, "_embed", new=AsyncMock(return_value=[[1.0, 0.0]])),
    ):
        result = await store.search("alice", "ECG")
    assert len(result) == 1 and result[0]["page"] == 2
    filters = client.query_points.call_args.kwargs["query_filter"]
    assert {c.key: c.match.value for c in filters.must} == {
        "user_id": "alice",
        "ready": True,
        "embedding_model": "embedding-model",
    }


async def test_delete_requires_both_tenant_and_document():
    store = KnowledgeStore(configured_settings())
    client = fake_client()
    with patch.object(store, "_client", return_value=client):
        await store.delete("alice", "doc")
    filters = client.delete.call_args.kwargs["points_selector"].filter
    assert {c.key: c.match.value for c in filters.must} == {
        "user_id": "alice",
        "document_id": "doc",
    }


async def test_upsert_is_staged_and_ids_differ_across_tenants():
    store = KnowledgeStore(configured_settings())
    client = fake_client()
    with (
        patch.object(store, "_client", return_value=client),
        patch.object(store, "_embed", new=AsyncMock(return_value=[[1.0, 0.0]])),
    ):
        await store.upsert("alice", "doc", "paper.pdf", [Chunk("hello", 1, 0)])
        await store.upsert("bob", "doc", "paper.pdf", [Chunk("hello", 1, 0)])
    points = [call.kwargs["points"][0] for call in client.upsert.call_args_list]
    assert points[0].id != points[1].id
    assert points[0].payload["ready"] is False
    assert client.set_payload.call_args.kwargs["payload"] == {"ready": True}
    assert [call[0] for call in client.method_calls].index("upsert") < [
        call[0] for call in client.method_calls
    ].index("set_payload")


async def test_embedding_failure_does_not_delete_existing_vectors():
    store = KnowledgeStore(configured_settings())
    client = fake_client()
    with (
        patch.object(store, "_client", return_value=client),
        patch.object(store, "_embed", new=AsyncMock(side_effect=ValueError("offline"))),
    ):
        with pytest.raises(ValueError, match="offline"):
            await store.upsert("alice", "doc", "paper.pdf", [Chunk("hello", 1, 0)])
    client.delete.assert_not_called()


async def test_dimension_mismatch_is_actionable():
    store = KnowledgeStore(configured_settings())
    client = fake_client()
    client.get_collection.return_value.config.params.vectors = models.VectorParams(
        size=3, distance=models.Distance.COSINE
    )
    with pytest.raises(ValueError, match="维度"):
        await store._ensure_collection(client)


async def test_missing_config_never_uses_fake_vectors():
    store = KnowledgeStore(Settings(_env_file=None))
    with pytest.raises(ValueError, match="QDRANT_URL"):
        await store.search("alice", "question")


@pytest.mark.parametrize("user,document", [("", None), ("alice", "")])
def test_empty_tenant_is_rejected(user, document):
    with pytest.raises(ValueError):
        _tenant_filter(user, document)


async def test_embedding_reorders_batch_and_rejects_wrong_dimensions():
    store = KnowledgeStore(configured_settings())
    client = AsyncMock()
    client.__aenter__.return_value = client
    request = httpx.Request("POST", "https://embedding.example/v1/embeddings")
    client.post.return_value = httpx.Response(
        200,
        request=request,
        json={
            "data": [
                {"index": 1, "embedding": [0, 1]},
                {"index": 0, "embedding": [1, 0]},
            ]
        },
    )
    with patch("research_agent.retrieval.httpx.AsyncClient", return_value=client):
        assert await store._embed(["first", "second"]) == [[1, 0], [0, 1]]
        client.post.return_value = httpx.Response(
            200, request=request, json={"data": [{"index": 0, "embedding": [1]}]}
        )
        with pytest.raises(ValueError, match="维度"):
            await store._embed(["first"])


async def test_retry_does_not_retry_bad_credentials():
    response = httpx.Response(401, request=httpx.Request("POST", "https://example.test"))
    operation = AsyncMock(
        side_effect=httpx.HTTPStatusError(
            "unauthorized", request=response.request, response=response
        )
    )
    with pytest.raises(ValueError, match="认证"):
        await _retry(operation)
    assert operation.await_count == 1


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
async def test_real_qdrant_client_roundtrip_preserves_tenant_isolation():
    """Exercise real Qdrant filter/point models without cloud credentials or network."""
    store = KnowledgeStore(configured_settings())
    client = AsyncQdrantClient(":memory:")
    real_close = client.close
    try:
        with (
            patch.object(store, "_client", return_value=client),
            patch.object(client, "close", new=AsyncMock()),
            patch.object(store, "_embed", new=AsyncMock(return_value=[[1.0, 0.0]])),
        ):
            await store.upsert("alice", "shared-id", "alice.pdf", [Chunk("Alice only", 2, 0)])
            await store.upsert("bob", "shared-id", "bob.pdf", [Chunk("Bob only", 4, 0)])
            alice = await store.search("alice", "study")
            assert [hit["text"] for hit in alice] == ["Alice only"]
            await store.delete("alice", "shared-id")
            assert await store.search("alice", "study") == []
            bob = await store.search("bob", "study")
            assert [hit["text"] for hit in bob] == ["Bob only"]
    finally:
        await real_close()
