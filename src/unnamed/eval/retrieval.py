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


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60, top: int = 10) -> list[str]:
    """Merge ranked lists: each item scores the sum of 1 / (k + rank) over the lists.

    k=60 is the usual constant from Cormack et al. (2009); it isn't tuned here.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))[:top]
