"""Build the report's result tables from the run records, so no number is retyped by hand.

Usage: python scripts/report_tables.py [--out docs/report/results.md]
Reads artifacts/runs/*.json. Rerun after every experiment; it overwrites the output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

RUNS = Path("artifacts/runs")


def _records(command: str) -> list[dict[str, Any]]:
    """Run records for one command, oldest first."""
    slug = command.replace(" ", "-")
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(RUNS.glob(f"*_{slug}.json"))
    ]


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f}%"


RETRIEVER_NAMES = {
    "bm25": "BM25",
    "all-MiniLM-L6-v2": "MiniLM, untrained",
    "retriever": "MiniLM, trained",
    "retriever_minilm_hn": "MiniLM, trained + hard negatives",
    "retriever_bge_hn": "BGE base, trained + hard negatives",
}


def _retriever_name(name: str) -> str | None:
    """Readable name, or None for the small trial run made on the Mac."""
    fused = name.startswith("hybrid: bm25 + ")
    model = name.removeprefix("hybrid: bm25 + ").rstrip("/").split("/")[-1]
    if model == "retriever_small":
        return None
    label = RETRIEVER_NAMES.get(model, model)
    return f"BM25 + {label} (fused)" if fused else label


def retrieval_tables() -> list[str]:
    """One table per split, combining every run; a later run's score for the same
    retriever replaces an earlier one."""
    lines: list[str] = []
    merged: dict[str, dict[str, dict[str, float]]] = {}
    runs: dict[str, list[str]] = {}
    for record in _records("eval retrieval"):
        split = record["results"]["split"]
        for name, values in record["results"]["scores"].items():
            label = _retriever_name(name)
            if label is not None:
                merged.setdefault(split, {})[label] = values
        runs.setdefault(split, []).append(record["run_id"])
    for split in ("dev", "test"):
        if split not in merged:
            continue
        scores = merged[split]
        ks = list(next(iter(scores.values())))
        lines += [
            f"**Retrieval, {split} split** (runs " + ", ".join(f"`{r}`" for r in runs[split]) + ")",
            "",
            "| Retriever | " + " | ".join(k.replace("recall@", "Recall@") for k in ks) + " |",
            "|---|" + "---|" * len(ks),
        ]
        for label, values in scores.items():
            lines.append(f"| {label} | " + " | ".join(f"{values[k]:.3f}" for k in ks) + " |")
        lines.append("")
    return lines


def training_table() -> list[str]:
    lines = [
        "**Training runs**",
        "",
        "| Run | Model | Training data | Average training loss |",
        "|---|---|---|---|",
    ]
    for command in ("train retriever", "train generator"):
        for number, record in enumerate(_records(command), 1):
            results = record["results"]
            size = results.get("pairs") or results.get("examples")
            unit = "pairs" if "pairs" in results else "examples"
            # Gemma runs are numbered in the order they were trained: v1, v2, v3.
            model = (
                f"Gemma 4 E4B LoRA v{number}"
                if command == "train generator"
                else _retriever_name(Path(results.get("model", "")).name)
                or "MiniLM, trial run on the Mac"
            )
            lines.append(
                f"| `{record['run_id']}` | {model} | {size:,} {unit} | "
                f"{results['training_loss']:.3f} |"
            )
    return [*lines, ""]


def generation_table() -> list[str]:
    runs = _records("eval generation")
    if not runs:
        return ["**Answers:** no runs on the project's questions yet.", ""]
    lines = [
        "**Answers** (automatic measures; wrong claims come from hand-judging)",
        "",
        "| Setup | Split | Mode | Answered / refused / blocked | Answered, answerable "
        "| Declined, unanswerable | Unsupported citations written "
        "| Unsupported citations shown | Relevant case retrieved |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for record in runs:
        results = record["results"]
        for arm, s in results["summary"].items():
            status = s["status"]
            counts = "/".join(
                str(status.get(name, 0)) for name in ("answered", "refused", "blocked")
            )
            label = results["label"]
            if results.get("sources") == "irrelevant":
                label += " (unrelated sources)"
            lines.append(
                f"| {label} | {results.get('split')} | {arm} | {counts} "
                f"| {_pct(s['answered_when_answerable'])} "
                f"| {_pct(s['declined_when_unanswerable'])} "
                f"| {_pct(s['unsupported_citation_rate_written'])} "
                f"| {_pct(s['unsupported_citation_rate_shown'])} "
                f"| {_pct(s['relevant_case_retrieved'])} |"
            )
    lookups = [
        (record["results"]["label"], arm, s["flagged_reporters_not_in_dataset"], items)
        for record in runs
        for arm, s in record["results"]["summary"].items()
        if s.get("flagged_reporters_not_in_dataset") is not None
        for items in [[i for i in record["results"]["items"] if i["arm"] == arm]]
    ]
    if lookups:
        lines.append("")
    for label, arm, rate, items in lookups:
        flagged = sum(i["reporters_flagged"] for i in items)
        missing = sum(i["reporters_not_in_dataset"] for i in items)
        lines.append(
            f"With no sources ({label}, {arm}), {flagged} reporter citations couldn't be "
            f"checked; {missing} of them ({_pct(rate)}) aren't in LePaRD's citation list "
            "either, so are likely invented."
        )
    return [*lines, ""]


def judgment_table() -> list[str]:
    runs = _records("eval score-judgments")
    if not runs:
        return ["**Wrong claims:** not judged yet.", ""]
    scores = runs[-1]["results"]
    lines = [
        f"**Wrong claims, hand-judged** (run `{runs[-1]['run_id']}`)",
        "",
        "| Setup / mode | Judged | Correct | Partial | Wrong | Wrong-claim rate |",
        "|---|---|---|---|---|---|",
    ]
    for arm, s in scores.items():
        lines.append(
            f"| {arm} | {s['judged']} | {s['correct']} | {s['partial']} | {s['wrong']} "
            f"| {_pct(s['wrong_claim_rate'])} |"
        )
    return [*lines, ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/report/results.md"))
    out = parser.parse_args().out
    lines = [
        "# Results tables",
        "",
        "Generated by `scripts/report_tables.py` from `artifacts/runs/`. Don't edit by hand;",
        "rerun the script instead.",
        "",
        *retrieval_tables(),
        *training_table(),
        *generation_table(),
        *judgment_table(),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
