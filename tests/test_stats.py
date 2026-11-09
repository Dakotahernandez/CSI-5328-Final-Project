"""Intervals, paired tests, and judge agreement."""

from __future__ import annotations

import pytest

from unnamed.eval.stats import cohen_kappa, mcnemar_exact, wilson


def test_wilson_matches_known_values():
    low, high = wilson(26, 26)
    assert low == pytest.approx(0.871, abs=0.001) and high == 1.0
    low, high = wilson(8, 8)
    assert low == pytest.approx(0.676, abs=0.001)
    low, high = wilson(0, 10)
    assert low == 0.0 and high == pytest.approx(0.278, abs=0.001)
    assert wilson(0, 0) is None


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    # Two discordant questions, both one way: p = 2 * (1/4) = 0.5.
    assert mcnemar_exact(2, 0) == pytest.approx(0.5)
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(3, 3) == 1.0


def test_cohen_kappa():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert cohen_kappa(["a", "a"], ["a", "a"]) is None
    assert cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])
