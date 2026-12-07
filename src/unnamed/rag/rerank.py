"""Relevance gate: a cross-encoder scores each (question, passage) pair together.

Retrieval embeds the question and the passage separately, so a passage on the same
topic that answers a different question can rank high. The gate drops passages whose
score is below a threshold (tuned on the dev questions only); with none left, the
pipeline refuses.
"""

from __future__ import annotations

import math

from unnamed.rag.results import SearchResult


class RelevanceGate:
    def __init__(self, model: str, min_score: float, keep: int | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model)
        self.min_score = min_score
        self.keep = keep

    def scores(self, question: str, results: list[SearchResult]) -> list[float]:
        if not results:
            return []
        raw = self._model.predict([(question, r.text) for r in results])
        out = []
        for value in raw:
            value = float(value)
            # Some cross-encoders return logits, others probabilities.
            out.append(value if 0.0 <= value <= 1.0 else 1 / (1 + math.exp(-value)))
        return out

    def filter(self, question: str, results: list[SearchResult]) -> list[SearchResult]:
        scored = sorted(zip(self.scores(question, results), results), key=lambda p: -p[0])
        kept = [r for s, r in scored if s >= self.min_score]
        return kept[: self.keep] if self.keep else kept
