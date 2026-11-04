"""Recall@k: is the passage the judge cited among the top k results?"""

from __future__ import annotations

from collections.abc import Iterable


def recall_at_k(ranked: Iterable[list[str]], gold: list[str], ks: list[int]) -> dict[str, float]:
    hits = dict.fromkeys(ks, 0)
    total = 0
    for results, answer in zip(ranked, gold, strict=True):
        total += 1
        for k in ks:
            hits[k] += answer in results[:k]
    return {f"recall@{k}": hits[k] / total if total else 0.0 for k in ks}
