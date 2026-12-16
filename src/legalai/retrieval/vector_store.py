"""Chroma vector store for statute sections, with optional cross-encoder reranking."""

from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path
from typing import Any

from legalai.retrieval.documents import dedupe_hits, sections_to_documents

logger = logging.getLogger(__name__)


class VectorStore:
    """Dense retrieval over statute sections (Chroma) + cross-encoder reranking.

    Heavy dependencies (chromadb, sentence-transformers) are imported lazily, and the
    cross-encoder is only loaded the first time a reranked query is made.
    """

    def __init__(
        self,
        persist_dir: str | Path,
        collection: str = "law_sections",
        embedding_model: str | None = None,
        top_k: int = 3,
        rerank: bool = True,
        rerank_candidates: int = 10,
        cross_encoder: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 100,
        max_doc_chars: int = 2000,
    ):
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError("chromadb is not installed: pip install -e '.[rag]'") from exc

        self.persist_dir = str(persist_dir)
        self.top_k = top_k
        self.rerank_default = rerank
        self.rerank_candidates = max(rerank_candidates, top_k)
        self.cross_encoder_name = cross_encoder
        self.batch_size = batch_size
        self.max_doc_chars = max_doc_chars
        self._cross_encoder = None
        self._schedule_cache: dict[str, list[dict[str, Any]]] = {}

        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=self.persist_dir, settings=ChromaSettings(anonymized_telemetry=False)
        )
        kwargs: dict[str, Any] = {"name": collection}
        if embedding_model:
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            kwargs["embedding_function"] = SentenceTransformerEmbeddingFunction(
                model_name=embedding_model
            )
        self._collection_kwargs = kwargs
        self.collection = self._open_collection()

    def _open_collection(self):
        try:
            return self._client.get_collection(**self._collection_kwargs)
        except Exception:  # missing collection: error type differs across chromadb versions
            return self._client.create_collection(
                metadata={"description": "Statute sections for RAG retrieval"},
                **self._collection_kwargs,
            )

    @classmethod
    def from_settings(cls, settings, **overrides) -> VectorStore:
        cfg = settings.section("retrieval")
        params = {
            "persist_dir": settings.paths.vector_db,
            "collection": cfg.get("collection", "law_sections"),
            "embedding_model": cfg.get("embedding_model"),
            "top_k": int(cfg.get("top_k", 3)),
            "rerank": bool(cfg.get("rerank", True)),
            "rerank_candidates": int(cfg.get("rerank_candidates", 10)),
            "cross_encoder": cfg.get("cross_encoder", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            "batch_size": int(cfg.get("batch_size", 100)),
            "max_doc_chars": int(cfg.get("max_doc_chars", 2000)),
        }
        params.update(overrides)
        return cls(**params)

    # ------------------------------------------------------------------ indexing
    def reset(self) -> None:
        with contextlib.suppress(Exception):  # the collection may not exist yet
            self._client.delete_collection(name=self._collection_kwargs["name"])
        self.collection = self._open_collection()
        self._schedule_cache.clear()

    def count(self) -> int:
        return self.collection.count()

    def acts(self) -> dict[str, int]:
        """Number of indexed documents per act."""
        counts: dict[str, int] = {}
        metadatas = self.collection.get(include=["metadatas"]).get("metadatas") or []
        for meta in metadatas:
            act = (meta or {}).get("act", "unknown")
            counts[act] = counts.get(act, 0) + 1
        return dict(sorted(counts.items()))

    def delete_act(self, act: str) -> int:
        ids = self.collection.get(where={"act": act}).get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        self._schedule_cache.pop(act, None)
        return len(ids)

    def index_sections(self, sections: list[dict[str, Any]], replace_act: bool = True) -> int:
        """Index sections. With ``replace_act`` existing documents of the same acts are removed first."""
        documents = sections_to_documents(sections, self.max_doc_chars)
        if not documents:
            return 0
        if replace_act:
            for act in {doc.metadata["act"] for doc in documents}:
                removed = self.delete_act(act)
                if removed:
                    logger.info("Removed %d stale documents for %s", removed, act)
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start : start + self.batch_size]
            self.collection.upsert(
                ids=[doc.id for doc in batch],
                documents=[doc.text for doc in batch],
                metadatas=[doc.metadata for doc in batch],
            )
        return len(documents)

    # ------------------------------------------------------------------ querying
    @property
    def cross_encoder(self):
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder %s", self.cross_encoder_name)
            self._cross_encoder = CrossEncoder(self.cross_encoder_name)
        return self._cross_encoder

    def query(
        self,
        text: str,
        n_results: int | None = None,
        rerank: bool | None = None,
        where: dict | None = None,
        include_schedules: bool = False,
    ) -> list[dict[str, Any]]:
        return self.query_batch([text], n_results, rerank, where, include_schedules)[0]

    def query_batch(
        self,
        texts: list[str],
        n_results: int | None = None,
        rerank: bool | None = None,
        where: dict | None = None,
        include_schedules: bool = False,
    ) -> list[list[dict[str, Any]]]:
        """Retrieve the top ``n_results`` sections for each query text."""
        if not texts:
            return []
        k = n_results or self.top_k
        rerank = self.rerank_default if rerank is None else rerank
        # Over-fetch: candidates for the reranker, plus headroom for duplicate hits.
        fetch = max(self.rerank_candidates if rerank else k, k) * 2
        fetch = min(fetch, max(self.count(), 1))
        raw = self.collection.query(
            query_texts=texts,
            n_results=fetch,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        results = []
        for i, text in enumerate(texts):
            hits = [
                {
                    "text": doc,
                    "act": meta.get("act", ""),
                    "section_id": meta.get("section_id", ""),
                    "title": meta.get("title", ""),
                    "metadata": meta.get("metadata", ""),
                    "chunk_number": meta.get("chunk_number"),
                    "similarity_score": 1.0 - float(dist),
                }
                for doc, meta, dist in zip(
                    raw["documents"][i], raw["metadatas"][i], raw["distances"][i]
                )
            ]
            hits = dedupe_hits(hits)
            if rerank and hits:
                hits = self._rerank(text, hits[: self.rerank_candidates])
            hits = hits[:k]
            if include_schedules:
                for hit in hits:
                    schedules = self.schedules_for_act(hit["act"])
                    if schedules:
                        hit["related_schedules"] = schedules
            results.append(hits)
        return results

    def _rerank(self, query: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pairs = [[query, f"{hit['title']} {hit['text']}"] for hit in hits]
        scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
        for hit, score in zip(hits, scores):
            hit["rerank_score"] = float(score)
        return sorted(hits, key=lambda hit: hit["rerank_score"], reverse=True)

    def schedules_for_act(self, act: str) -> list[dict[str, Any]]:
        """All schedule documents of an act (cached per act)."""
        if act not in self._schedule_cache:
            got = self.collection.get(where={"act": act}, include=["documents", "metadatas"])
            self._schedule_cache[act] = [
                {
                    "text": doc,
                    "act": act,
                    "section_id": meta.get("section_id", ""),
                    "title": meta.get("title", ""),
                }
                for doc, meta in zip(got.get("documents") or [], got.get("metadatas") or [])
                if "schedule" in str(meta.get("metadata", "")).lower()
            ]
        return self._schedule_cache[act]

    def timed_query_batch(
        self, texts: list[str], **kwargs
    ) -> tuple[list[list[dict[str, Any]]], float]:
        """``query_batch`` plus the average latency per query in seconds."""
        start = time.perf_counter()
        results = self.query_batch(texts, **kwargs)
        return results, (time.perf_counter() - start) / max(len(texts), 1)
