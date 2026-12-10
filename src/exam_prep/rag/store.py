from __future__ import annotations

import logging
import re
import uuid
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient, models

from exam_prep.models import Difficulty, PastQuestion

if TYPE_CHECKING:
    from collections.abc import Sequence

    from exam_prep.config import Settings
    from exam_prep.rag.embeddings import Embedder

log = logging.getLogger(__name__)

_NAMESPACE = uuid.UUID("6f1d3a8e-5c2b-4e7a-9d10-1b2c3d4e5f60")


_HOST_PORT_RE = re.compile(r"[\w.-]+:\d+")


def make_qdrant_client(url: str) -> QdrantClient:
    if url == ":memory:":
        return QdrantClient(":memory:")
    if _HOST_PORT_RE.fullmatch(url):
        url = f"http://{url}"
    if url.startswith(("http://", "https://")):
        return QdrantClient(url=url, timeout=10)
    return QdrantClient(path=url)


class QuestionBank:
    def __init__(self, client: QdrantClient, embedder: Embedder, collection: str) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = collection

    @classmethod
    def from_settings(cls, settings: Settings, embedder: Embedder) -> QuestionBank:
        return cls(make_qdrant_client(settings.qdrant_url), embedder, settings.qdrant_collection)

    def check_vector_size(self) -> None:
        if not self.client.collection_exists(self.collection):
            return
        vectors = self.client.get_collection(self.collection).config.params.vectors
        if isinstance(vectors, models.VectorParams) and vectors.size != self.embedder.dim:
            raise ValueError(
                f"коллекция «{self.collection}» собрана для векторов размерности {vectors.size}, "
                f"а модель эмбеддингов даёт {self.embedder.dim}; "
                "пересоздайте её: exam-prep seed"
            )

    def ensure_collection(self, *, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if exists:
            self.check_vector_size()
        if not exists:
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=self.embedder.dim, distance=models.Distance.COSINE
                ),
            )
            self.client.create_payload_index(
                self.collection, "topic_id", field_schema=models.PayloadSchemaType.KEYWORD
            )

    def upsert(self, questions: Sequence[PastQuestion]) -> int:
        if not questions:
            return 0
        self.ensure_collection()
        vectors = self.embedder.embed_documents([q.text for q in questions])
        self.client.upsert(
            self.collection,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(_NAMESPACE, q.id)),
                    vector=vec,
                    payload=q.model_dump(mode="json"),
                )
                for q, vec in zip(questions, vectors, strict=True)
            ],
        )
        return len(questions)

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def similar(
        self,
        query: str,
        *,
        topic_id: str | None = None,
        limit: int = 3,
        exclude_texts: Sequence[str] = (),
    ) -> list[PastQuestion]:
        if not self.client.collection_exists(self.collection):
            return []
        vector = self.embedder.embed_query(query)
        flt = (
            models.Filter(
                must=[
                    models.FieldCondition(key="topic_id", match=models.MatchValue(value=topic_id))
                ]
            )
            if topic_id
            else None
        )
        hits = self.client.query_points(
            self.collection,
            query=vector,
            query_filter=flt,
            limit=limit + len(exclude_texts),
            with_payload=True,
        ).points
        if not hits and topic_id:  # unknown topic → fall back to global similarity
            return self.similar(query, limit=limit, exclude_texts=exclude_texts)
        excluded = {t.strip().lower() for t in exclude_texts}
        out: list[PastQuestion] = []
        for hit in hits:
            payload = dict(hit.payload or {})
            payload["score"] = round(hit.score, 4)
            payload["difficulty"] = Difficulty(payload.get("difficulty", "medium"))
            question = PastQuestion.model_validate(payload)
            if question.text.strip().lower() not in excluded:
                out.append(question)
        return out[:limit]
