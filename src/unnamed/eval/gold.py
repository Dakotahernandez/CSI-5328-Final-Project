"""Gold question set: schema helpers and the dev/test split.

The gold file is JSONL, one question per line:

    {"id": "...", "question": "...", "relevant_case_ids": [...],
     "split": "dev" | "test", ...}

``answerable`` is derived: a question with a non-empty ``relevant_case_ids`` is
answerable; the deliberately unanswerable questions have an empty list.

The split is stratified over answerability so dev and test both contain each
kind of question, and it is written INTO the file exactly once. Tuning runs on
dev only; reported metrics come from test only; the file itself is the proof
they were disjoint.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

VALID_SPLITS = ("dev", "test")


def _load(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if "question" not in record:
                raise ValueError(f"{path}:{lineno}: missing 'question' field")
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no questions found")
    return records


def load_questions(path: Path | str, split: str | None = None) -> list[dict[str, Any]]:
    """Read and validate the question file, optionally one split of it."""
    records = _load(Path(path))
    if split is None:
        return records
    if not all(record.get("split") for record in records):
        raise ValueError(f"{path} has no split yet. Run: unnamed eval split-gold")
    return [record for record in records if record["split"] == split]


def is_answerable(record: dict[str, Any]) -> bool:
    return bool(record.get("relevant_case_ids"))


def _stable_key(record: dict[str, Any]) -> str:
    """Deterministic ordering key, independent of file order."""
    basis = str(record.get("id") or record["question"])
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()


def split_gold(
    path: Path | str,
    *,
    dev_fraction: float,
    seed: int,
    force: bool = False,
) -> dict[str, Any]:
    """Assign ``split`` to every question, stratified, seeded, and idempotent.

    Refuses to reassign an existing split unless ``force`` is passed: a silent
    re-split would move questions between tuning and evaluation and
    invalidate every number derived from the previous assignment.
    """
    path = Path(path)
    records = _load(path)

    already = [r for r in records if r.get("split")]
    if already and not force:
        raise ValueError(
            f"{len(already)} of {len(records)} questions already carry a split. "
            "The assignment is intentionally stable; pass --force to recompute "
            "(this invalidates any tuning or evaluation already run)."
        )

    strata: dict[bool, list[dict[str, Any]]] = {}
    for record in records:
        strata.setdefault(is_answerable(record), []).append(record)

    summary_strata: dict[str, dict[str, int]] = {}
    for answerable, members in sorted(strata.items()):
        members.sort(key=_stable_key)
        # Each stratum gets its own deterministic generator so adding questions
        # to one stratum does not reshuffle the others.
        rng = random.Random(f"{seed}|{answerable}")
        rng.shuffle(members)
        n_dev = round(dev_fraction * len(members))
        # A stratum with >=2 members must land on both sides of the split.
        if len(members) >= 2:
            n_dev = min(max(n_dev, 1), len(members) - 1)
        for i, record in enumerate(members):
            record["split"] = "dev" if i < n_dev else "test"
        label = "answerable" if answerable else "unanswerable"
        summary_strata[label] = {
            "dev": n_dev,
            "test": len(members) - n_dev,
        }

    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)

    return {
        "path": str(path),
        "total": len(records),
        "dev": sum(v["dev"] for v in summary_strata.values()),
        "test": sum(v["test"] for v in summary_strata.values()),
        "strata": summary_strata,
    }
