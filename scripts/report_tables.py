"""Build the report's result tables from the run records, so no number is retyped by hand.

Usage: python scripts/report_tables.py [--out docs/report/results.md]
Reads artifacts/runs/*.json. Rerun after every experiment; it overwrites the output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from unnamed.eval.stats import mcnemar_exact, wilson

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


def _pct_ci(successes: int, total: int) -> str:
    """"92% (75–98)": the rate and its 95% Wilson interval."""
    interval = wilson(successes, total)
    if interval is None:
        return "–"
    low, high = interval
    return f"{successes / total * 100:.0f}% ({low * 100:.0f}–{high * 100:.0f})"


def _p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _queries(record: dict[str, Any], split: str) -> int:
    """How many queries a retrieval run scored. Older records didn't store it, so it
    comes from the cap in their config, which every run reached."""
    return record["results"].get("queries") or record["config"]["train"]["retriever"][
        f"max_{split}_pairs"
    ]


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
    sizes: dict[str, dict[str, int]] = {}
    runs: dict[str, list[str]] = {}
    for record in _records("eval retrieval"):
        split = record["results"]["split"]
        for name, values in record["results"]["scores"].items():
            label = _retriever_name(name)
            if label is not None:
                merged.setdefault(split, {})[label] = values
                sizes.setdefault(split, {})[label] = _queries(record, split)
        runs.setdefault(split, []).append(record["run_id"])
    for split in ("dev", "test"):
        if split not in merged:
            continue
        scores = merged[split]
        ks = list(next(iter(scores.values())))
        lines += [
            f"**Retrieval, {split} split** (runs " + ", ".join(f"`{r}`" for r in runs[split]) + ")",
            "",
            "| Retriever | " + " | ".join(k.replace("recall@", "Recall@") for k in ks)
            + f" | {ks[-1].replace('recall@', 'Recall@')} 95% interval |",
            "|---|" + "---|" * (len(ks) + 1),
        ]
        for label, values in scores.items():
            n = sizes[split][label]
            low, high = wilson(round(values[ks[-1]] * n), n)
            lines.append(
                f"| {label} | " + " | ".join(f"{values[k]:.3f}" for k in ks)
                + f" | {low:.3f}–{high:.3f} |"
            )
        lines += [
            "",
            f"Each retriever is scored on the same {n:,} queries; the interval is Wilson's. "
            "Two retrievers whose intervals overlap may still differ, since they are scored "
            "on the same queries, but a gap smaller than about 0.02 shouldn't be relied on.",
            "",
        ]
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
        "| Setup | Split | Mode | Answered / refused / blocked | Answered, answerable (95%) "
        "| Declined, unanswerable (95%) | Unsupported citations written "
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
            elif results.get("sources") == "near-miss":
                label += " (answer's cases removed)"
            elif "indomain" in str(results.get("questions", "")):
                label += " (in-domain unanswerable)"
            rows = [i for i in results["items"] if i["arm"] == arm]
            answerable = [i for i in rows if i["answerable"]]
            unanswerable = [i for i in rows if not i["answerable"]]
            answered = sum(i["status"] == "answered" for i in answerable)
            declined = sum(i["status"] != "answered" for i in unanswerable)
            lines.append(
                f"| {label} | {results.get('split')} | {arm} | {counts} "
                f"| {_pct_ci(answered, len(answerable))} "
                f"| {_pct_ci(declined, len(unanswerable))} "
                f"| {_pct(s['unsupported_citation_rate_written'])} "
                f"| {_pct(s['unsupported_citation_rate_shown'])} "
                f"| {_pct(s['relevant_case_retrieved'])} |"
            )
    if any(record["results"].get("sources") == "near-miss" for record in runs):
        lines += [
            "",
            "Rows marked \"answer's cases removed\" search as usual but drop every case "
            "labeled as answering the question, so the right behavior is to refuse; "
            "\"Answered, answerable\" there counts answers given without the cases that "
            "answer. The answer key may miss a case that also answers, so those answers "
            "are hand-judged.",
        ]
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
            "either. That list is only a rough filter: each of those was looked up by hand "
            "in `docs/report/citation_check.md`."
        )
    return [*lines, ""]


# Pairs worth comparing: (label, arm) for each side. Both must answer the same questions.
PAIRS = [
    (("base-trained", "full"), ("v3-trained", "full"), "Does training Gemma help?"),
    (("base-trained", "full"), ("base-bm25", "full"), "Does the trained retriever help?"),
    (("v3-trained", "full"), ("v3-bm25", "full"), "Does it help trained Gemma?"),
    (("base-bm25", "rag"), ("base-bm25", "full"), "Do the checks cost answers?"),
]


def paired_table() -> list[str]:
    """Exact McNemar tests on answerable test questions answered, setup against setup."""
    items: dict[tuple[str, str], dict[str, bool]] = {}
    for record in _records("eval generation"):
        results = record["results"]
        if results.get("split") != "test" or results.get("sources", "retrieved") != "retrieved":
            continue
        for item in results["items"]:
            if item["answerable"]:
                items.setdefault((results["label"], item["arm"]), {})[item["question_id"]] = (
                    item["status"] == "answered"
                )
    rows = []
    for first, second, question in PAIRS:
        if first not in items or second not in items:
            continue
        shared = items[first].keys() & items[second].keys()
        only_first = sum(items[first][q] and not items[second][q] for q in shared)
        only_second = sum(items[second][q] and not items[first][q] for q in shared)
        rows.append(
            f"| {question} | {'/'.join(first)} vs. {'/'.join(second)} | {len(shared)} "
            f"| {only_first} | {only_second} | {mcnemar_exact(only_first, only_second):.2f} |"
        )
    if not rows:
        return []
    return [
        "**Paired comparisons** (answerable test questions answered; exact McNemar test)",
        "",
        "| Question | Setups | Questions | Only the first answered | Only the second "
        "| p |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "Only questions one setup answered and the other didn't count. With so few, "
        "p below 0.05 needs at least 6 of them, all one way.",
        "",
    ]


# Hard tests, where refusing is right: two models on the same questions.
HARD_PAIRS = [
    ("nearmiss-base-trained", "nearmiss-v3-trained", "Answer's cases removed", "base vs. v3"),
    ("indomain-base-trained", "indomain-v3-trained", "In-domain unanswerable", "base vs. v3"),
    ("nearmiss-base-trained", "nearmiss-v4-trained", "Answer's cases removed", "base vs. v4"),
    ("indomain-base-trained", "indomain-v4-trained", "In-domain unanswerable", "base vs. v4"),
    ("nearmiss-v3-trained", "nearmiss-v4-trained", "Answer's cases removed", "v3 vs. v4"),
    ("indomain-v3-trained", "indomain-v4-trained", "In-domain unanswerable", "v3 vs. v4"),
]


def hard_paired_table() -> list[str]:
    """Exact McNemar tests on the hard tests: which model answered when it shouldn't."""
    items: dict[tuple[str, str], dict[str, bool]] = {}
    for record in _records("eval generation"):
        results = record["results"]
        for item in results["items"]:
            items.setdefault((results["label"], item["arm"]), {})[item["question_id"]] = (
                item["status"] == "answered"
            )
    rows = []
    for one, two, test, models in HARD_PAIRS:
        for arm in ("rag", "full"):
            first, second = items.get((one, arm)), items.get((two, arm))
            if first is None or second is None:
                continue
            shared = first.keys() & second.keys()
            only_first = sum(first[q] and not second[q] for q in shared)
            only_second = sum(second[q] and not first[q] for q in shared)
            rows.append(
                f"| {test} | {models} | {arm} | {len(shared)} | {sum(first[q] for q in shared)} "
                f"| {sum(second[q] for q in shared)} | {only_first} | {only_second} "
                f"| {mcnemar_exact(only_first, only_second):.2f} |"
            )
    if not rows:
        return []
    return [
        "**Hard tests, model against model** (questions answered when refusing was right; "
        "exact McNemar test)",
        "",
        "| Test | Models | Mode | Questions | First answered | Second answered "
        "| Only the first | Only the second | p |",
        "|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "An answer here isn't always wrong: with the answer's cases removed, another case "
        "may still answer the question, which is what the judging settles.",
        "",
    ]


def support_table() -> list[str]:
    """How much of each shown answer's wording is in the passages it cites. No judge."""
    from statistics import mean

    from unnamed.config import load_config
    from unnamed.verify.support import answer_support

    pattern = load_config().verify.citation_markers.pattern
    rows = []
    for record in _records("eval generation"):
        results = record["results"]
        for arm in results["summary"]:
            if arm == "alone":
                continue
            scores = []
            for item in results["items"]:
                if item["arm"] != arm or item["status"] != "answered":
                    continue
                passages = {s["passage_id"]: s["text"] for s in item["sources"]}
                support = answer_support(item["answer"], passages, pattern)
                scores.append((support.mean or 0.0, support.lowest or 0.0))
            if scores:
                rows.append(
                    f"| {results['label']} | {results.get('split')} | {arm} | {len(scores)} "
                    f"| {mean(s[0] for s in scores):.2f} | {mean(s[1] for s in scores):.2f} |"
                )
    if not rows:
        return []
    return [
        "**Source support** (no judge: the share of each sentence's content words found "
        "in the passages it cites)",
        "",
        "| Setup | Split | Mode | Answers shown | Mean sentence | Weakest sentence |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "A paraphrase scores low and reused wording scores high, so this is a rough guide, "
        "but it needs no judge. Base Gemma and v4 restate their sources; v3 writes from memory.",
        "",
    ]


# Setups compared on how many answerable questions each answered correctly.
CORRECT_PAIRS = [
    ("base-trained/full", "v3-trained/full", "Base Gemma vs. v3, trained retriever"),
    ("base-trained/full", "base-bm25/full", "Trained retriever vs. BM25, base Gemma"),
    ("v3-trained/full", "v3-bm25/full", "Trained retriever vs. BM25, v3"),
    ("base-bm25/full", "base-bm25/alone", "Base Gemma with sources vs. without"),
    ("nearmiss-base-trained/full", "nearmiss-v3-trained/full",
     "Base Gemma vs. v3, answer's cases removed"),
    ("v4-trained/full", "v3-trained/full", "v4 vs. v3, trained retriever"),
    ("base-trained/full", "v4-trained/full", "Base Gemma vs. v4, trained retriever"),
    ("base-bm25/full", "v4-bm25/full", "Base Gemma vs. v4, BM25"),
    ("nearmiss-v4-trained/full", "nearmiss-v3-trained/full",
     "v4 vs. v3, answer's cases removed"),
    ("nearmiss-base-trained/full", "nearmiss-v4-trained/full",
     "Base Gemma vs. v4, answer's cases removed"),
    ("dev-base-trained/full", "dev-v4-trained/full", "Base Gemma vs. v4, dev questions"),
    # Small students, trained on base E4B's grounded answers: did training help, and how
    # far is each from the teacher?
    ("e2b-trained/full", "e2b-base/full", "Gemma E2B trained vs. untrained"),
    ("qwen1.7b-trained/full", "qwen1.7b-base/full", "Qwen3 1.7B trained vs. untrained"),
    ("qwen0.6b-trained/full", "qwen0.6b-base/full", "Qwen3 0.6B trained vs. untrained"),
    ("smol360m-trained/full", "smol360m-base/full", "SmolLM2 360M trained vs. untrained"),
    ("base-trained/full", "e2b-trained/full", "Teacher (E4B) vs. trained Gemma E2B"),
    ("base-trained/full", "qwen1.7b-trained/full", "Teacher (E4B) vs. trained Qwen3 1.7B"),
    ("base-trained/full", "qwen0.6b-trained/full", "Teacher (E4B) vs. trained Qwen3 0.6B"),
    ("base-trained/full", "smol360m-trained/full", "Teacher (E4B) vs. trained SmolLM2 360M"),
    # Qwen3 4B, round 1's recipe (docs/training-log.md, "Qwen3 4B plan").
    ("qwen4b-trained/full", "qwen4b-base/full", "Qwen3 4B trained vs. untrained"),
    ("qwen4b-trained/full", "qwen1.7b-trained/full", "Trained Qwen3 4B vs. trained Qwen3 1.7B"),
    ("base-trained/full", "qwen4b-trained/full", "Teacher (E4B) vs. trained Qwen3 4B"),
    # Round 2 (docs/training-log.md, "Round 2 plan"): each variant against the last.
    ("qwen1.7b-A/full", "qwen1.7b-trained/full", "Qwen3 1.7B: all-layer LoRA vs. round 1"),
    ("qwen1.7b-B/full", "qwen1.7b-A/full", "Qwen3 1.7B: + on-topic distractors vs. A"),
    ("qwen1.7b-C/full", "qwen1.7b-B/full", "Qwen3 1.7B: + DPO vs. B"),
    ("qwen0.6b-A/full", "qwen0.6b-trained/full", "Qwen3 0.6B: all-layer LoRA vs. round 1"),
    ("qwen0.6b-B/full", "qwen0.6b-A/full", "Qwen3 0.6B: + on-topic distractors vs. A"),
    ("qwen0.6b-C/full", "qwen0.6b-B/full", "Qwen3 0.6B: + DPO vs. B"),
    ("nearmiss-qwen1.7b-B/full", "nearmiss-qwen1.7b-trained/full",
     "Qwen3 1.7B B vs. round 1, answer's cases removed"),
    ("nearmiss-qwen0.6b-C/full", "nearmiss-qwen0.6b-trained/full",
     "Qwen3 0.6B C vs. round 1, answer's cases removed"),
]


def _judged() -> tuple[dict[str, Any], list[str]]:
    """Scores per setup from every scoring run; a later run replaces an earlier one's."""
    scores: dict[str, Any] = {}
    run_ids = []
    for record in _records("eval score-judgments"):
        scores |= record["results"]
        run_ids.append(record["run_id"])
    return scores, run_ids


def judgment_table() -> list[str]:
    scores, run_ids = _judged()
    if not scores:
        return ["**Wrong claims:** not judged yet.", ""]
    lines = [
        "**Wrong claims, judged** (runs " + ", ".join(f"`{r}`" for r in run_ids) + ")",
        "",
        "| Setup / mode | Judged | Correct | Partial | Wrong | Wrong-claim rate (95%) "
        "| Correct, of answerable asked (95%) | Outdated | Hedged | Refusal |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    asked: dict[str, list[str]] = {
        f"{record['results']['label']}/{arm}": [
            i["question_id"]
            for i in record["results"]["items"]
            if i["arm"] == arm and i["answerable"]
        ]
        for record in _records("eval generation")
        for arm in record["results"]["summary"]
    }
    for arm, s in scores.items():
        wrong = s["partial"] + s["wrong"]
        correct = s.get("correct_answerable")
        total = len(asked.get(arm, []))
        notes = s.get("notes") or {}
        lines.append(
            f"| {arm} | {s['judged']} | {s['correct']} | {s['partial']} | {s['wrong']} "
            f"| {_pct_ci(wrong, s['judged'])} "
            f"| {_pct_ci(correct, total) if correct is not None else '–'} "
            f"| {notes.get('outdated', '–')} | {notes.get('hedged', '–')} "
            f"| {notes.get('refusal', '–')} |"
        )
    lines += [
        "",
        "Partial counts as wrong. \"Correct, of answerable asked\" divides by every "
        "answerable question put to that setup, refusals and blocked answers included. "
        "Outdated, hedged and refusal count the judge's notes (`docs/judging.md`): the "
        "law has changed since the sources, the answer says the sources don't settle "
        "the question, or it is a refusal the matcher missed.",
    ]
    rows = []
    for first, second, question in CORRECT_PAIRS:
        # A setup that was asked but answered nothing (untrained Qwen3 0.6B refused every
        # test question) has no judged answers: it got none right.
        if not all(s in scores or asked.get(s) for s in (first, second)):
            continue
        a = scores[first].get("by_question") if first in scores else {}
        b = scores[second].get("by_question") if second in scores else {}
        shared = set(asked.get(first, [])) & set(asked.get(second, []))
        if a is None or b is None or not shared:
            continue
        only_first = sum(a.get(q) == "correct" and b.get(q) != "correct" for q in shared)
        only_second = sum(b.get(q) == "correct" and a.get(q) != "correct" for q in shared)
        rows.append(
            f"| {question} | {first} vs. {second} | {len(shared)} "
            f"| {sum(a.get(q) == 'correct' for q in shared)} "
            f"| {sum(b.get(q) == 'correct' for q in shared)} "
            f"| {only_first} | {only_second} | {_p(mcnemar_exact(only_first, only_second))} |"
        )
    if rows:
        lines += [
            "",
            "**Correct answers, setup against setup** (answerable test questions; exact "
            "McNemar test)",
            "",
            "| Comparison | Setups | Questions | First correct | Second correct "
            "| Only the first | Only the second | p |",
            "|---|---|---|---|---|---|---|---|",
            *rows,
            "",
            "A question counts as correct only if the setup answered it and the answer was "
            "judged correct.",
        ]
    agreement = _records("eval agreement")
    if agreement:
        a = agreement[-1]["results"]
        kappa = "–" if a["kappa"] is None else f"{a['kappa']:.2f}"
        kappa_wrong = "–" if a["kappa_wrong_claim"] is None else f"{a['kappa_wrong_claim']:.2f}"
        lines += [
            "",
            f"Two judges labeled the same {a['items']} answers separately (run "
            f"`{agreement[-1]['run_id']}`): they agreed on {_pct(a['agreement'])}, "
            f"Cohen's kappa {kappa} over the three labels and {kappa_wrong} on whether "
            "the answer is wrong.",
        ]
    return [*lines, ""]


SETUP_NAMES = {
    "base-trained/full": "Base Gemma, trained retriever",
    "v4-trained/full": "v4, trained retriever",
    "v3-trained/full": "v3, trained retriever",
    "base-bm25/full": "Base Gemma, BM25",
    "v4-bm25/full": "v4, BM25",
    "v3-bm25/full": "v3, BM25",
    "nearmiss-base-trained/full": "Base Gemma, answer's cases removed",
    "nearmiss-v4-trained/full": "v4, answer's cases removed",
    "nearmiss-v3-trained/full": "v3, answer's cases removed",
}


def support_check_table() -> list[str]:
    """The trained support check: how well it ranks answers, and what blocking does."""
    runs = _records("eval support-check")
    if not runs:
        return []
    r = runs[-1]["results"]
    lines = [
        f"**Trained support check** (run `{runs[-1]['run_id']}`; {r['judged_answers']} judged "
        f"answers written from sources, {r['judged_correct']} judged correct, "
        f"{r['questions']} questions)",
        "",
        "| Method | Uses the judge's labels | AUC |",
        "|---|---|---|",
    ]
    lines += [f"| {name} | no | {value:.3f} |" for name, value in r["auc_without_labels"].items()]
    for name, value in r["auc_cross_validated"].items():
        spread = r.get("auc_repeated", {}).get(name)
        more = f" (five more splits: {spread['mean']:.3f} ± {spread['sd']:.3f})" if spread else ""
        lines.append(f"| {name} | yes, cross-validated | {value:.3f}{more} |")
    pairs = r["training_pairs"]
    lines += [
        "",
        "AUC is the chance that a judged-correct answer scores above one judged not correct; "
        "0.5 is guessing. The methods without labels score an answer by its weakest "
        f"sentence. The made-up pairs ({pairs['supported']:,} supported, "
        f"{pairs['unsupported']:,} not) are easy on their own terms (AUC "
        f"{pairs['held_out_auc']:.2f} on held-out pairs) and that doesn't carry over to real "
        "answers. The cross-validated models never score an answer to a question they "
        "trained on.",
        "",
        f"**What the check does** (logistic regression; blocks an answer scoring below "
        f"{r['keep_correct']:.0%} of the correct answers it trained on). Over all judged "
        f"answers it blocks {r['wrong_blocked']} of {r['wrong_total']} with a wrong claim and "
        f"{r['correct_blocked']} of {r['correct_total']} correct ones.",
        "",
        "| Setup (full system) | Shown | With a wrong claim | Shown after the check "
        "| With a wrong claim | Correct answers blocked |",
        "|---|---|---|---|---|---|",
    ]
    for setup, name in SETUP_NAMES.items():
        t = r["check_by_setup"].get(setup)
        if t:
            lines.append(
                f"| {name} | {t['shown']} | {t['wrong']} ({_pct(t['wrong'] / t['shown'])}) "
                f"| {t['kept']} | {t['kept_wrong']} ({_pct(t['kept_wrong'] / max(t['kept'], 1))}) "
                f"| {t['correct_blocked']} |"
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
        *paired_table(),
        *hard_paired_table(),
        *support_table(),
        *judgment_table(),
        *support_check_table(),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
