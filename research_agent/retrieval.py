"""Tenant-scoped Qdrant Cloud retrieval with an explicit embedding provider."""

import asyncio
import json
import math
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TypeVar
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid5

import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from research_agent.api_usage import record_attempt, record_response
from research_agent.config import Settings
from research_agent.documents import Chunk

T = TypeVar("T")


async def _retry(operation: Callable[[], Awaitable[T]]) -> T:
    """Retry transient network/429/5xx errors only; never retry authorization errors."""
    for attempt in range(3):
        try:
            async with asyncio.timeout(60):
                return await operation()
        except (httpx.TransportError, ResponseHandlingException, TimeoutError):
            if attempt == 2:
                raise ValueError("知识库服务暂时不可用，请稍后重试。") from None
        except (httpx.HTTPStatusError, UnexpectedResponse) as exc:
            status = (
                exc.response.status_code
                if isinstance(exc, httpx.HTTPStatusError)
                else exc.status_code
            )
            if status not in {408, 429, 500, 502, 503, 504}:
                if status in {401, 403}:
                    raise ValueError("知识库服务认证失败，请检查 Qdrant 或嵌入服务密钥。") from None
                raise ValueError(f"知识库服务请求失败（HTTP {status}），请检查服务配置。") from None
            if attempt == 2:
                raise ValueError("知识库服务繁忙，请稍后重试。") from None
        await asyncio.sleep(0.5 * 2**attempt)
    raise RuntimeError("Unreachable retry state")


def _tenant_filter(user_id: str, document_id: str | None = None) -> models.Filter:
    if not user_id or (document_id is not None and not document_id):
        raise ValueError("知识库操作需要明确的用户和文档标识。")
    conditions = [models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))]
    if document_id is not None:
        conditions.append(
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
        )
    return models.Filter(must=conditions)


TENANT_INDEX = models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)


class QdrantStore:
    payload_indexes = {"user_id": TENANT_INDEX}

    def __init__(self, settings: Settings, collection: str):
        self.settings = settings
        self.collection = collection

    def _check_config(self, *, embeddings: bool = True) -> None:
        if not self.settings.qdrant_url or not self.settings.qdrant_api_key:
            raise ValueError("请在 .env 配置 QDRANT_URL 和 QDRANT_API_KEY 后重试入库。")
        url = urlparse(self.settings.qdrant_url)
        if url.scheme != "https" or not url.hostname or url.username or url.password:
            raise ValueError("QDRANT_URL 必须是无内嵌凭证的 HTTPS 云服务地址。")
        if embeddings:
            if not all(
                (
                    self.settings.embedding_base_url,
                    self.settings.embedding_api_key,
                    self.settings.embedding_model,
                )
            ):
                raise ValueError(
                    "请配置 EMBEDDING_BASE_URL、EMBEDDING_API_KEY、EMBEDDING_MODEL；对话模型不提供默认嵌入。"
                )
            embedding_url = urlparse(self.settings.embedding_base_url)
            if (
                embedding_url.scheme != "https"
                or not embedding_url.hostname
                or embedding_url.username
            ):
                raise ValueError("EMBEDDING_BASE_URL 必须是无内嵌凭证的 HTTPS 地址。")
            if not 1 <= self.settings.embedding_dimensions <= 65536:
                raise ValueError("EMBEDDING_DIMENSIONS 配置无效。")

    def _client(self) -> AsyncQdrantClient:
        return AsyncQdrantClient(
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key,
            timeout=30,
            trust_env=False,
        )

    @asynccontextmanager
    async def _connection(self):
        client = self._client()
        try:
            yield client
        finally:
            await client.close()

    async def _ensure_collection(self, client: AsyncQdrantClient) -> None:
        exists = await _retry(lambda: client.collection_exists(self.collection))
        if not exists:

            async def create() -> None:
                try:
                    await client.create_collection(
                        collection_name=self.collection,
                        vectors_config=models.VectorParams(
                            size=self.settings.embedding_dimensions,
                            distance=models.Distance.COSINE,
                        ),
                    )
                except UnexpectedResponse as exc:
                    # Another request (or a timed-out earlier attempt) may have created it.
                    if exc.status_code != 409:
                        raise

            await _retry(create)
        info = await _retry(lambda: client.get_collection(self.collection))
        vectors = info.config.params.vectors
        if (
            not isinstance(vectors, models.VectorParams)
            or vectors.size != self.settings.embedding_dimensions
        ):
            raise ValueError("Qdrant 集合维度不匹配，请使用新集合或保持原嵌入模型及维度。")
        if vectors.distance != models.Distance.COSINE:
            raise ValueError("Qdrant 集合必须使用 Cosine 距离，请配置新集合。")
        for field, schema in self.payload_indexes.items():
            if field not in info.payload_schema:
                await _retry(
                    lambda field=field, schema=schema: client.create_payload_index(
                        collection_name=self.collection,
                        field_name=field,
                        field_schema=schema,
                        wait=True,
                    )
                )

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        async with httpx.AsyncClient(timeout=45, follow_redirects=False, trust_env=False) as client:
            for offset in range(0, len(texts), self.settings.embedding_batch_size):
                batch = texts[offset : offset + self.settings.embedding_batch_size]

                async def request() -> httpx.Response:
                    service = f"embedding:{self.settings.embedding_model}"
                    record_attempt(service)
                    response = await client.post(
                        self.settings.embedding_base_url.rstrip("/") + "/embeddings",
                        headers={"Authorization": f"Bearer {self.settings.embedding_api_key}"},
                        json={"model": self.settings.embedding_model, "input": batch},
                    )
                    record_response(service, response, tokens=True)
                    response.raise_for_status()
                    return response

                response = await _retry(request)
                try:
                    items = response.json()["data"]
                    if not isinstance(items, list) or len(items) != len(batch):
                        raise ValueError
                    if sorted(item["index"] for item in items) != list(range(len(batch))):
                        raise ValueError
                    for item in sorted(items, key=lambda entry: entry["index"]):
                        vector = item["embedding"]
                        if (
                            not isinstance(vector, list)
                            or len(vector) != self.settings.embedding_dimensions
                        ):
                            raise ValueError
                        if any(
                            isinstance(v, bool)
                            or not isinstance(v, (float, int))
                            or not math.isfinite(v)
                            for v in vector
                        ):
                            raise ValueError
                        if not any(vector):
                            raise ValueError
                        vectors.append([float(value) for value in vector])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        "嵌入服务返回格式或向量维度异常，请核对 EMBEDDING_DIMENSIONS。"
                    ) from exc
        return vectors


class KnowledgeStore(QdrantStore):
    payload_indexes = {
        **QdrantStore.payload_indexes,
        "document_id": models.PayloadSchemaType.KEYWORD,
        "embedding_model": models.PayloadSchemaType.KEYWORD,
        "ready": models.PayloadSchemaType.BOOL,
    }

    def __init__(self, settings: Settings):
        super().__init__(settings, settings.qdrant_collection)

    async def upsert(self, user_id: str, document_id: str, name: str, chunks: list[Chunk]) -> None:
        self._check_config()
        document_filter = _tenant_filter(user_id, document_id)
        if not chunks:
            raise ValueError("文档没有可索引的文本块。")
        if len({chunk.index for chunk in chunks}) != len(chunks):
            raise ValueError("文档分块标识重复。")
        # Embed before replacing existing points; embedding failures leave old content intact.
        vectors = await self._embed([chunk.text for chunk in chunks])
        async with self._connection() as client:
            await self._ensure_collection(client)
            await _retry(
                lambda: client.delete(
                    collection_name=self.collection,
                    points_selector=models.FilterSelector(filter=document_filter),
                    wait=True,
                )
            )
            for offset in range(0, len(chunks), 64):
                points = [
                    models.PointStruct(
                        id=str(
                            uuid5(NAMESPACE_URL, json.dumps([user_id, document_id, chunk.index]))
                        ),
                        vector=vector,
                        payload={
                            "user_id": user_id,
                            "document_id": document_id,
                            "name": name,
                            "text": chunk.text,
                            "page": chunk.page,
                            "chunk_index": chunk.index,
                            "section": chunk.section,
                            "embedding_model": self.settings.embedding_model,
                            "ready": False,
                        },
                    )
                    for chunk, vector in zip(
                        chunks[offset : offset + 64], vectors[offset : offset + 64], strict=True
                    )
                ]
                await _retry(
                    lambda points=points: client.upsert(
                        collection_name=self.collection,
                        points=points,
                        wait=True,
                    )
                )
            # Failed/interrupted batches stay invisible to retrieval until every chunk exists.
            await _retry(
                lambda: client.set_payload(
                    collection_name=self.collection,
                    payload={"ready": True},
                    points=document_filter,
                    wait=True,
                )
            )

    async def search(self, user_id: str, query: str, limit: int = 8) -> list[dict]:
        self._check_config()
        filters = _tenant_filter(user_id)
        if not query.strip():
            return []
        if len(query) > 8000:
            raise ValueError("知识库查询过长，请将查询缩短至 8000 字符以内。")
        if not 1 <= limit <= 30:
            raise ValueError("检索条数必须介于 1 和 30。")
        filters.must.extend(
            [
                models.FieldCondition(
                    key="embedding_model",
                    match=models.MatchValue(value=self.settings.embedding_model),
                ),
                models.FieldCondition(key="ready", match=models.MatchValue(value=True)),
            ]
        )
        async with self._connection() as client:
            if not await _retry(lambda: client.collection_exists(self.collection)):
                return []
            await self._ensure_collection(client)
            vector = (await self._embed([query]))[0]
            result = await _retry(
                lambda: client.query_points(
                    collection_name=self.collection,
                    query=vector,
                    query_filter=filters,
                    limit=limit,
                    with_payload=True,
                    with_vectors=False,
                )
            )
            matches = []
            for hit in result.points:
                payload = hit.payload or {}
                # Defense in depth: never trust an unfiltered result from a remote adapter.
                if payload.get("user_id") != user_id or payload.get("ready") is not True:
                    continue
                if payload.get("embedding_model") != self.settings.embedding_model:
                    continue
                matches.append(
                    {
                        "document_id": payload.get("document_id"),
                        "name": payload.get("name"),
                        "text": payload.get("text", ""),
                        "page": payload.get("page"),
                        "chunk_index": payload.get("chunk_index"),
                        "section": payload.get("section", ""),
                        "score": hit.score,
                    }
                )
            return matches

    async def delete(self, user_id: str, document_id: str) -> None:
        # Deleting vectors should still work if the embedding service is unavailable.
        self._check_config(embeddings=False)
        document_filter = _tenant_filter(user_id, document_id)
        async with self._connection() as client:
            if await _retry(lambda: client.collection_exists(self.collection)):
                await _retry(
                    lambda: client.delete(
                        collection_name=self.collection,
                        points_selector=models.FilterSelector(filter=document_filter),
                        wait=True,
                    )
                )
