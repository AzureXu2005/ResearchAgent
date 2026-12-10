"""Qdrant similarity retrieval for cross-conversation memories."""

import json
import math
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import models
from sqlalchemy import select

from research_agent.agent.context_store import _terms
from research_agent.config import Settings
from research_agent.models import Memory
from research_agent.retrieval import QdrantStore, _retry, _tenant_filter


class MemoryIndex(QdrantStore):
    def __init__(self, settings: Settings):
        super().__init__(settings, settings.qdrant_memory_collection)

    @property
    def configured(self) -> bool:
        return all((
            self.settings.qdrant_url, self.settings.qdrant_api_key,
            self.settings.embedding_base_url, self.settings.embedding_api_key,
            self.settings.embedding_model,
        ))

    async def sync_and_search(
        self, user_id: str, memories: list[dict], query: str = "",
    ) -> list[dict]:
        self._check_config()
        if not self.collection.strip() or self.collection == self.settings.qdrant_collection:
            raise ValueError("长期记忆需要与文档知识库不同的 Qdrant 集合。")
        filters = _tenant_filter(user_id)
        current = {}
        for memory in memories:
            point_id = str(uuid5(NAMESPACE_URL, json.dumps([user_id, memory["id"]])))
            data = json.dumps(
                [self.settings.embedding_base_url, self.settings.embedding_model,
                 memory["kind"], memory["content"]],
                ensure_ascii=False,
            )
            current[point_id] = (memory, sha256(data.encode()).hexdigest())
        async with self._connection() as client:
            if not current and not await _retry(lambda: client.collection_exists(self.collection)):
                return []
            if current:
                await self._ensure_collection(client)
            indexed = {}
            offset = None
            while True:
                page, offset = await _retry(
                    lambda: client.scroll(
                        collection_name=self.collection, scroll_filter=filters, offset=offset,
                        limit=64, with_payload=["user_id", "version"], with_vectors=False,
                    )
                )
                indexed.update({
                    str(point.id): point.payload.get("version")
                    for point in page
                    if point.payload and point.payload.get("user_id") == user_id
                })
                if offset is None:
                    break
            obsolete = [
                point_id for point_id, version in indexed.items()
                if point_id not in current or current[point_id][1] != version
            ]
            if obsolete:
                await _retry(lambda: client.delete(
                    collection_name=self.collection,
                    points_selector=models.FilterSelector(filter=models.Filter(
                        must=[*filters.must, models.HasIdCondition(has_id=obsolete)],
                    )),
                    wait=True,
                ))
            changed = [
                (point_id, memory, version)
                for point_id, (memory, version) in current.items()
                if indexed.get(point_id) != version
            ]
            if changed:
                vectors = await self._embed([memory["content"] for _, memory, _ in changed])
                points = [
                    models.PointStruct(
                        id=point_id, vector=vector,
                        payload={
                            "user_id": user_id, "version": version,
                            "kind": memory["kind"], "content": memory["content"],
                        },
                    )
                    for (point_id, memory, version), vector in zip(changed, vectors, strict=True)
                ]
                await _retry(lambda: client.upsert(
                    collection_name=self.collection, points=points, wait=True,
                ))
            if not query.strip() or not current:
                return []
            vector = (await self._embed([query[:8000]]))[0]
            results = await _retry(lambda: client.query_points(
                collection_name=self.collection, query=vector, query_filter=filters,
                limit=len(current), score_threshold=self.settings.memory_similarity_threshold,
                with_payload=["user_id", "version"], with_vectors=False,
            ))
            matches = []
            for hit in results.points:
                entry = current.get(str(hit.id))
                payload = hit.payload or {}
                if (
                    entry and payload.get("user_id") == user_id
                    and payload.get("version") == entry[1]
                    and hit.score >= self.settings.memory_similarity_threshold
                ):
                    matches.append(entry[0])
            return matches


def memory_snapshot(sessions, user_id: str) -> list[dict]:
    with sessions() as db:
        return [
            {"id": row.id, "kind": row.kind, "content": row.content}
            for row in db.scalars(select(Memory).where(Memory.user_id == user_id))
        ]


def keyword_memories(memories: list[dict], query: str) -> list[dict]:
    query_terms = _terms(query)
    query_norm = math.hypot(*query_terms.values())
    if not query_norm:
        return []
    ranked = []
    for memory in memories:
        terms = _terms(memory["content"])
        overlap = sum(weight * terms.get(term, 0.0) for term, weight in query_terms.items())
        if overlap:
            ranked.append((overlap / (query_norm * math.hypot(*terms.values())), memory))
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    return [memory for _, memory in ranked]


def memory_context(ranked: list[dict]) -> list[dict]:
    selected = []
    budget = 6000
    for memory in ranked:
        size = len(memory["content"])
        if size <= budget:
            selected.append({"kind": memory["kind"], "content": memory["content"]})
            budget -= size
        if len(selected) == 8:
            break
    return selected
