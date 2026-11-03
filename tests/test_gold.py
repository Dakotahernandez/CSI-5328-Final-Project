"""Gold-set split."""

from __future__ import annotations

import json

import pytest

from unnamed.eval.gold import is_answerable, split_gold


def _write(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def _questions(n_ans=10, n_unans=4):
    out = []
    for i in range(n_ans):
        out.append({"id": f"a{i}", "question": f"Answerable {i}?",
                    "relevant_case_ids": [f"c{i}"]})
    for i in range(n_unans):
        out.append({"id": f"u{i}", "question": f"Unanswerable {i}?",
                    "relevant_case_ids": []})
    return out


def test_split_is_written_into_the_file(tmp_path):
    path = tmp_path / "gold.jsonl"
    _write(path, _questions())
    summary = split_gold(path, dev_fraction=0.4, seed=42)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(r["split"] in ("dev", "test") for r in records)
    assert summary["dev"] + summary["test"] == 14


def test_split_is_deterministic(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write(a, _questions())
    _write(b, _questions())
    split_gold(a, dev_fraction=0.4, seed=42)
    split_gold(b, dev_fraction=0.4, seed=42)
    assert a.read_text() == b.read_text()


def test_split_changes_with_seed(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write(a, _questions(20, 8))
    _write(b, _questions(20, 8))
    split_gold(a, dev_fraction=0.4, seed=42)
    split_gold(b, dev_fraction=0.4, seed=99)
    assert a.read_text() != b.read_text()


def test_every_stratum_lands_on_both_sides(tmp_path):
    """Unanswerable questions must exist in both dev and test, or tuning
    and evaluation cannot both measure refusal."""
    path = tmp_path / "gold.jsonl"
    _write(path, _questions(n_ans=30, n_unans=3))
    summary = split_gold(path, dev_fraction=0.4, seed=42)
    for stratum, counts in summary["strata"].items():
        assert counts["dev"] >= 1, stratum
        assert counts["test"] >= 1, stratum


def test_resplit_refused_without_force(tmp_path):
    path = tmp_path / "gold.jsonl"
    _write(path, _questions())
    split_gold(path, dev_fraction=0.4, seed=42)
    with pytest.raises(ValueError, match="already carry a split"):
        split_gold(path, dev_fraction=0.4, seed=42)
    split_gold(path, dev_fraction=0.4, seed=42, force=True)  # explicit override ok


def test_stratified_over_answerability(tmp_path):
    path = tmp_path / "gold.jsonl"
    _write(path, _questions())
    summary = split_gold(path, dev_fraction=0.4, seed=42)
    assert set(summary["strata"]) == {"answerable", "unanswerable"}


def test_answerable_derived_from_relevant_cases():
    assert is_answerable({"relevant_case_ids": ["c1"]})
    assert not is_answerable({"relevant_case_ids": []})
    assert not is_answerable({})
