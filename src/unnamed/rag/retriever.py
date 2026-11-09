"""Build the configured retriever: BM25 keywords or dense vectors."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any, Protocol

from unnamed.config import Config


class Retriever(Protocol):
    def search(self, question: str, top_k: int) -> list[tuple[str, float]]: ...


class DenseRetriever:
    """Exact nearest-neighbour search, small enough not to need an index."""

    def __init__(
        self,
        model_name: str,
        passages: list[tuple[str, str]],
        device: str = "auto",
        cache_dir: Path | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        kwargs: dict[str, Any] = {} if device == "auto" else {"device": device}
        self._model = SentenceTransformer(model_name, **kwargs)
        self._ids = [passage_id for passage_id, _ in passages]
        self._vectors = self._passage_vectors(model_name, passages, cache_dir)

    def _passage_vectors(
        self, model_name: str, passages: list[tuple[str, str]], cache_dir: Path | None
    ) -> Any:
        """Encoding every passage takes minutes on a CPU, so keep the result on disk.

        The file is named after the model's weights and the exact passages, so a
        retrained model or a reloaded database gets its own file.
        """
        import numpy as np

        if cache_dir is None:
            return self._encode([text for _, text in passages])
        digest = hashlib.sha256(model_name.encode("utf-8"))
        weights = Path(model_name) / "model.safetensors"
        if weights.exists():
            digest.update(hashlib.sha256(weights.read_bytes()).digest())
        for passage_id, text in passages:
            digest.update(f"{passage_id}\0{text}\0".encode())
        path = cache_dir / f"dense_{digest.hexdigest()[:16]}.npy"
        if path.exists():
            return np.load(path)
        vectors = self._encode([text for _, text in passages])
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def _encode(self, texts: list[str]) -> Any:
        return self._model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )

    def rank_all(self, queries: list[str], k: int) -> list[list[str]]:
        import numpy as np

        scores = self._encode(queries) @ self._vectors.T
        top = np.argsort(-scores, axis=1)[:, :k]
        return [[self._ids[i] for i in row] for row in top]

    def search(self, question: str, top_k: int) -> list[tuple[str, float]]:
        import numpy as np

        scores = (self._encode([question]) @ self._vectors.T)[0]
        top = np.argsort(-scores)[:top_k]
        return [(self._ids[i], float(scores[i])) for i in top]


def dense_model_name(cfg: Config) -> str:
    """The named model, else the trained retriever if it exists, else the base model."""
    if cfg.retrieval.dense_model:
        named = Path(cfg.retrieval.dense_model)
        local = named if named.is_absolute() else cfg.project_root / named
        return str(local) if local.exists() else cfg.retrieval.dense_model
    trained = Path(cfg.train.retriever.output)
    trained = trained if trained.is_absolute() else cfg.project_root / trained
    return str(trained) if trained.exists() else cfg.embedding.model


def build_retriever(cfg: Config, conn: sqlite3.Connection) -> Retriever:
    if cfg.retrieval.mode == "bm25":
        from unnamed.rag.bm25 import Bm25Index

        return Bm25Index.from_database(conn, cfg.retrieval.stopwords)
    rows = conn.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id").fetchall()
    passages = [(row["chunk_id"], row["text"]) for row in rows]
    return DenseRetriever(
        dense_model_name(cfg), passages, cfg.embedding.device, cfg.paths.vectors
    )
