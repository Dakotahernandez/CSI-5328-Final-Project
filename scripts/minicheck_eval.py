"""Score MiniCheck as a support check on every answer already judged.

Round 2 turns MiniCheck on only if it ranks answers better than the lexical support
score and the trained check (docs/training-log.md, "Round 2 plan"). This scores each
judged answer written from sources by its weakest claim, and reports AUC against the AI
judge's labels (correct against partial or wrong), for all answers, the round 1 sheets,
and the small-model sheets. Runs on a laptop.

    .venv/bin/python scripts/minicheck_eval.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from unnamed.config import load_config
from unnamed.runs import save_run
from unnamed.verify.minicheck import MiniCheck
from unnamed.verify.support import answer_support

# As for the trained check: the cut-off that keeps this share of correct answers,
# chosen on the round 1 answers.
KEEP_CORRECT = 0.95


def judged(pattern: str) -> list[dict[str, Any]]:
    """One record per judged answer written from sources (a setup and question)."""
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(Path("artifacts/runs").glob("*eval-generation.json")):
        results = json.loads(path.read_text(encoding="utf-8"))["results"]
        for item in results["items"]:
            runs[(f"{results['label']}/{item['arm']}", item["question_id"])] = item
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for sheet in sorted(Path("artifacts/judging").glob("*.csv")):
        key_path = sheet.with_suffix(".key.json")
        if not key_path.exists():
            continue
        key = json.loads(key_path.read_text(encoding="utf-8"))
        with sheet.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                setup, question_id = key[row["item"]]["arm"], key[row["item"]]["question_id"]
                item = runs.get((setup, question_id))
                if item is None or item["arm"] == "alone" or not row["judgment"]:
                    continue
                passages = {s["passage_id"]: s["text"] for s in item["sources"]}
                seen[(setup, question_id)] = {
                    "setup": setup, "question_id": question_id, "sheet": sheet.name,
                    "answer": item["answer"],
                    "passages": passages, "correct": int(row["judgment"] == "correct"),
                    "lexical": answer_support(item["answer"], passages, pattern).lowest,
                }
    return list(seen.values())


def _auc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return round(float(roc_auc_score(labels, scores)), 3)


def main() -> None:
    cfg = load_config()
    pattern = cfg.verify.citation_markers.pattern
    answers = judged(pattern)
    print(f"{len(answers)} judged answers written from sources")
    checker = MiniCheck()
    scores = checker.answer_scores([(a["answer"], a["passages"]) for a in answers], pattern)
    for answer, score in zip(answers, scores, strict=True):
        # An answer with no cited claim has nothing for either check to vouch for.
        answer["minicheck"] = 0.0 if score is None else score
        answer["lexical"] = answer["lexical"] or 0.0

    round_1 = sorted(a["minicheck"] for a in answers
                     if a["correct"] and not a["sheet"].startswith("small-"))
    threshold = round_1[int((1 - KEEP_CORRECT) * len(round_1))]
    print(f"Cut-off keeping {KEEP_CORRECT:.0%} of round 1's correct answers: {threshold:.4f}")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for answer in answers:
        groups["all"].append(answer)
        groups["small models" if answer["sheet"].startswith("small-") else "round 1"].append(answer)
    results: dict[str, Any] = {}
    for name, group in groups.items():
        labels = [a["correct"] for a in group]
        blocked = [a for a in group if a["minicheck"] < threshold]
        results[name] = {
            "answers": len(group),
            "correct": sum(labels),
            "auc_minicheck": _auc(labels, [a["minicheck"] for a in group]),
            "auc_lexical": _auc(labels, [a["lexical"] for a in group]),
            "blocked": len(blocked),
            "blocked_wrong": sum(1 - a["correct"] for a in blocked),
            "blocked_correct": sum(a["correct"] for a in blocked),
        }
        print(name, results[name])
    by_setup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for answer in answers:
        by_setup[answer["setup"]].append(answer)
    results["by_setup"] = {
        setup: {
            "shown": len(group),
            "wrong": sum(1 - a["correct"] for a in group),
            "kept": sum(a["minicheck"] >= threshold for a in group),
            "kept_wrong": sum((1 - a["correct"]) for a in group if a["minicheck"] >= threshold),
        }
        for setup, group in sorted(by_setup.items())
    }
    results["threshold"] = threshold
    results["keep_correct"] = KEEP_CORRECT
    results["scores"] = [
        {"setup": a["setup"], "question_id": a["question_id"], "correct": a["correct"],
         "minicheck": round(a["minicheck"], 4), "lexical": round(a["lexical"], 4)}
        for a in answers
    ]
    results["mean_score_correct"] = float(
        np.mean([a["minicheck"] for a in answers if a["correct"]])
    )
    results["mean_score_wrong"] = float(
        np.mean([a["minicheck"] for a in answers if not a["correct"]])
    )
    print(f"Run record: {save_run(cfg, 'eval minicheck', results)}")


if __name__ == "__main__":
    main()
