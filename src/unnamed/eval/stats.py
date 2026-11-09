"""Small-sample statistics for the report: intervals, paired tests, and judge agreement.

With about 30 test questions, a difference of one or two answers is noise. These say how
much: a Wilson interval for each rate, an exact McNemar test for two setups answering the
same questions, and Cohen's kappa for two judges labeling the same answers.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion. Unlike the normal approximation, it
    stays inside [0, 1] and is sensible at 0/n and n/n."""
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs: questions where only the
    first setup succeeded, and where only the second did. Questions both got right or
    both got wrong say nothing about which is better."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    k = min(only_first, only_second)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    """Agreement between two judges beyond what chance would give. None when it is
    undefined: no items, or both judges used a single label for everything."""
    if len(first) != len(second):
        raise ValueError("Both judges must label the same items")
    n = len(first)
    if n == 0:
        return None
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    counts_a, counts_b = Counter(first), Counter(second)
    expected = sum(counts_a[label] * counts_b[label] for label in counts_a) / n**2
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)
