"""BM25 keyword search over stored passages, the keyword baseline."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Collection

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"\w+")


def tokenize(text: str, stopwords: Collection[str] = ()) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in stopwords]


class Bm25Index:
    def __init__(self, passages: list[tuple[str, str]], stopwords: Collection[str] = ()) -> None:
        self._stopwords = frozenset(stopwords)
        self._ids = [passage_id for passage_id, _ in passages]
        self._bm25 = (
            BM25Okapi([tokenize(text, self._stopwords) for _, text in passages])
            if passages
            else None
        )

    @classmethod
    def from_database(
        cls, conn: sqlite3.Connection, stopwords: Collection[str] = ()
    ) -> Bm25Index:
        # Sorted so ties always break the same way, whatever order rows were stored in.
        rows = conn.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id").fetchall()
        return cls([(row["chunk_id"], row["text"]) for row in rows], stopwords)

    def search(self, question: str, top_k: int) -> list[tuple[str, float]]:
        """Best passages first. A passage sharing no word with the question is left out."""
        tokens = tokenize(question, self._stopwords)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self._ids[i]))
        return [(self._ids[i], float(scores[i])) for i in order[:top_k] if scores[i] > 0]
