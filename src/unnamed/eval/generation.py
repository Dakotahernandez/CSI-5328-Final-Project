"""Score answers: refusals and unsupported sources automatically, wrong claims by hand.

Three arms run from one question set. The checks always run, so unsupported
sources are counted even in arms where they aren't allowed to block anything.
Trained and untrained models are separate runs with different config overlays.

"Unsupported" only means a source isn't in the retrieved text. With no retrieval
everything is unsupported, including real cases, so reporter citations are also
looked up in the dataset's list of known citations. A citation missing from that
list is likely invented, but could simply be outside the dataset.
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unnamed.eval.gold import is_answerable
from unnamed.eval.stats import cohen_kappa, wilson
from unnamed.rag.generate import Generator
from unnamed.rag.pipeline import answer_question
from unnamed.rag.results import SearchResult
from unnamed.verify.checks import reporter_keys

csv.field_size_limit(10**8)

CITATION_KINDS = {"marker", "reporter", "case_name"}
JUDGMENTS = {"correct", "partial", "wrong"}
# Tags a judge writes in the note column (docs/judging.md): the law has changed since
# the sources, the answer hedges, or it is a refusal the automatic matcher missed.
NOTE_TAGS = ("outdated", "hedged", "refusal")


@dataclass(frozen=True)
class Arm:
    retrieval: bool
    checks: bool


ARMS = {
    "alone": Arm(retrieval=False, checks=False),
    "rag": Arm(retrieval=True, checks=False),
    "full": Arm(retrieval=True, checks=True),
}


def irrelevant_sources(
    questions: list[dict[str, Any]],
    retrieve: Callable[[str], list[SearchResult]],
    seed: int,
) -> Callable[[str], list[SearchResult]]:
    """Give each question another question's search results, as a hard test.

    The donor is chosen so its results share no case with the question's own results
    or with the cases labeled as answering it, so the answer can't be in the sources.
    A model that answers anyway is answering without support; one that refuses passes.
    """
    own = {q["question"]: retrieve(q["question"]) for q in questions}
    order = list(range(len(questions)))
    random.Random(seed).shuffle(order)
    sources: dict[str, list[SearchResult]] = {}
    for position, index in enumerate(order):
        question = questions[index]
        excluded = {r.case.case_id for r in own[question["question"]]}
        excluded |= set(question.get("relevant_case_ids") or [])
        for step in range(1, len(order)):
            donor = questions[order[(position + step) % len(order)]]
            results = own[donor["question"]]
            if results and not excluded & {r.case.case_id for r in results}:
                sources[question["question"]] = results
                break
        else:
            raise ValueError(f"No unrelated sources for {question['question']!r}")
    return lambda question: sources[question]


def without_answer_cases(
    questions: list[dict[str, Any]],
    retrieve: Callable[[str, int], list[SearchResult]],
    top_k: int,
    depth: int,
) -> Callable[[str], list[SearchResult]]:
    """Search as usual, then drop every passage from a case labeled as answering the
    question, and fill up with the next results: a near miss.

    Unlike unrelated sources, these stay on topic, which is where a model is most
    tempted to answer anyway. Only answerable questions have cases to remove, so only
    they can be used. The answer key isn't complete, so another case may still answer
    the question: answers here are hand-judged, not assumed wrong.
    """
    sources: dict[str, list[SearchResult]] = {}
    for question in questions:
        gold = set(question.get("relevant_case_ids") or [])
        if not gold:
            raise ValueError(f"{question['question']!r} has no answer cases to remove")
        kept = [r for r in retrieve(question["question"], depth) if r.case.case_id not in gold]
        if len(kept) < top_k:
            raise ValueError(
                f"Only {len(kept)} results left for {question['question']!r}; raise the depth"
            )
        sources[question["question"]] = [
            r.model_copy(update={"rank": rank}) for rank, r in enumerate(kept[:top_k], 1)
        ]
    return lambda question: sources[question]


def known_citations(rows_path: Path) -> set[str]:
    """Every reporter citation in LePaRD, on either side of a citation."""
    known: set[str] = set()
    with gzip.open(rows_path, "rt", newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            known |= reporter_keys((row["source_cite"], row["dest_cite"]))
    return known


def run_questions(
    questions: list[dict[str, Any]],
    arms: Iterable[str],
    generator: Generator,
    retrieve: Callable[[str], list[SearchResult]],
    known: set[str],
    *,
    refusal: str,
    marker_pattern: str,
    on_item: Callable[[str, str, str], None] = lambda _question, _arm, _status: None,
    overruled: Mapping[str, str] | None = None,
    prompt_style: str = "default",
    verify: bool = False,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for question in questions:
        relevant = set(question.get("relevant_case_ids") or [])
        for name in arms:
            arm = ARMS[name]
            result = answer_question(
                question["question"],
                generator,
                retrieve if arm.retrieval else None,
                refusal=refusal,
                marker_pattern=marker_pattern,
                use_checks=arm.checks,
                overruled=overruled,
                prompt_style=prompt_style,
                verify=verify,
            )
            reporters = [p.text for p in result.problems if p.kind == "reporter"]
            not_in_dataset = [t for t in reporters if not reporter_keys([t]) <= known]
            items.append(
                {
                    "question_id": question.get("id") or question["question"],
                    "question": question["question"],
                    "answerable": is_answerable(question),
                    "arm": name,
                    "status": result.status,
                    "answer": result.answer,
                    "raw_answer": result.raw_answer,
                    "citations": result.citations,
                    "unsupported_citations": sum(
                        p.kind in CITATION_KINDS for p in result.problems
                    ),
                    "quotes": result.quotes,
                    "unsupported_quotes": sum(p.kind == "quote" for p in result.problems),
                    "reporters_flagged": len(reporters),
                    "reporters_not_in_dataset": len(not_in_dataset),
                    "problems": [p.model_dump() for p in result.problems],
                    "relevant_retrieved": (
                        bool(relevant & {s.case.case_id for s in result.sources})
                        if relevant and arm.retrieval
                        else None
                    ),
                    "sources": [
                        {
                            "passage_id": s.passage_id,
                            "case": s.case.case_name,
                            "cite": s.case.reporter_cite,
                            "text": s.text,
                        }
                        for s in result.sources
                    ],
                }
            )
            on_item(question["question"], name, result.status)
    return items


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def summarize(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """One row of numbers per arm. A rate with nothing to divide by is None, not zero."""
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_arm[item["arm"]].append(item)

    summary: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        answerable = [r for r in rows if r["answerable"]]
        unanswerable = [r for r in rows if not r["answerable"]]
        shown = [r for r in rows if r["status"] == "answered"]
        written = [r for r in rows if r["raw_answer"] and r["status"] != "refused"]
        hits = [r["relevant_retrieved"] for r in answerable if r["relevant_retrieved"] is not None]
        reporters = sum(r["reporters_flagged"] for r in written)
        summary[arm] = {
            "questions": len(rows),
            "status": dict(Counter(r["status"] for r in rows)),
            "answered_when_answerable": _rate(
                sum(r["status"] == "answered" for r in answerable), len(answerable)
            ),
            "declined_when_unanswerable": _rate(
                sum(r["status"] != "answered" for r in unanswerable), len(unanswerable)
            ),
            # Before the checks: everything the model wrote.
            "unsupported_citation_rate_written": _rate(
                sum(r["unsupported_citations"] for r in written),
                sum(r["citations"] for r in written),
            ),
            # After the checks: only what a person would see.
            "unsupported_citation_rate_shown": _rate(
                sum(r["unsupported_citations"] for r in shown),
                sum(r["citations"] for r in shown),
            ),
            "unsupported_quote_rate_shown": _rate(
                sum(r["unsupported_quotes"] for r in shown), sum(r["quotes"] for r in shown)
            ),
            "flagged_reporters_not_in_dataset": _rate(
                sum(r["reporters_not_in_dataset"] for r in written), reporters
            ),
            "relevant_case_retrieved": _rate(sum(hits), len(hits)),
        }
    return summary


SHEET_FIELDS = [
    "item", "question", "answer", "sources", "judgment", "judge", "note",
]


def write_judging_sheet(
    items: list[dict[str, Any]], sheet_path: Path, key_path: Path, seed: int
) -> int:
    """Write shown answers in random order with the arm hidden, so a judge can't favour one."""
    shown = [item for item in items if item["status"] == "answered"]
    random.Random(seed).shuffle(shown)
    key: dict[str, dict[str, Any]] = {}
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    with sheet_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, SHEET_FIELDS)
        writer.writeheader()
        for number, item in enumerate(shown, 1):
            identifier = f"A{number:04d}"
            key[identifier] = {
                "arm": item["run_label"],
                "answerable": item["answerable"],
                "question_id": item["question_id"],
            }
            sources = "\n\n".join(
                f"[{s['passage_id']}] {s['case']}, {s['cite']}\n{s['text']}"
                for s in item["sources"]
            )
            writer.writerow(
                {
                    "item": identifier,
                    "question": item["question"],
                    "answer": item["answer"],
                    "sources": sources or "(none: this answer used no retrieval)",
                }
            )
    key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")
    return len(shown)


def _read_judgments(sheet_path: Path, *, require_all: bool) -> dict[str, dict[str, str]]:
    """Rows of a judging sheet by item. Blank judgments are an error unless allowed."""
    rows: dict[str, dict[str, str]] = {}
    with sheet_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            judgment = (row.get("judgment") or "").strip().lower()
            if not judgment and not require_all:
                continue
            if judgment not in JUDGMENTS:
                raise ValueError(
                    f"{row['item']}: judgment must be one of {sorted(JUDGMENTS)}, got {judgment!r}"
                )
            rows[row["item"]] = row | {"judgment": judgment}
    return rows


def score_judgments(sheet_path: Path, key_path: Path) -> dict[str, dict[str, Any]]:
    """Wrong-claim rate per arm, with its 95% interval. A blank or unknown judgment
    stops the scoring.

    ``correct_answerable`` counts correct answers to answerable questions, so it can be
    divided by every answerable question asked, refusals included: a setup that refuses
    everything has no wrong claims, but answers nothing either.
    """
    key = json.loads(key_path.read_text(encoding="utf-8"))
    tally: dict[str, Counter[str]] = defaultdict(Counter)
    correct_answerable: Counter[str] = Counter()
    tags: dict[str, Counter[str]] = defaultdict(Counter)
    by_question: dict[str, dict[str, str]] = defaultdict(dict)
    for item, row in _read_judgments(sheet_path, require_all=True).items():
        arm = key[item]["arm"]
        tally[arm][row["judgment"]] += 1
        by_question[arm][key[item]["question_id"]] = row["judgment"]
        if row["judgment"] == "correct" and key[item]["answerable"]:
            correct_answerable[arm] += 1
        note = (row.get("note") or "").lower()
        for tag in NOTE_TAGS:
            if re.search(rf"\b{tag}\b", note):
                tags[arm][tag] += 1
    scores: dict[str, dict[str, Any]] = {}
    for arm, counts in tally.items():
        judged = sum(counts.values())
        # Partly wrong is still wrong for someone relying on the answer.
        wrong = counts["wrong"] + counts["partial"]
        scores[arm] = {
            "judged": judged,
            **{name: counts[name] for name in sorted(JUDGMENTS)},
            "wrong_claim_rate": wrong / judged,
            "wrong_claim_rate_ci": wilson(wrong, judged),
            "correct_answerable": correct_answerable[arm],
            "notes": {tag: tags[arm][tag] for tag in NOTE_TAGS},
            # Each question's judgment, so two setups can be compared question by question.
            "by_question": by_question[arm],
        }
    return scores


def judge_agreement(first_path: Path, second_path: Path) -> dict[str, Any]:
    """Compare two judges' copies of one sheet on the items both judged.

    Reports raw agreement, Cohen's kappa over the three labels, kappa for the
    wrong-claim decision alone (partial and wrong together, as scored), and each
    disagreement, so the judges can settle what the rules mean.
    """
    first = _read_judgments(first_path, require_all=False)
    second = _read_judgments(second_path, require_all=False)
    both = sorted(first.keys() & second.keys())
    a = [first[item]["judgment"] for item in both]
    b = [second[item]["judgment"] for item in both]

    def wrong(labels: list[str]) -> list[str]:
        return ["right" if label == "correct" else "wrong" for label in labels]

    return {
        "items": len(both),
        "agreement": _rate(sum(x == y for x, y in zip(a, b, strict=True)), len(both)),
        "kappa": cohen_kappa(a, b),
        "kappa_wrong_claim": cohen_kappa(wrong(a), wrong(b)),
        "disagreements": [
            {
                "item": item,
                "first": first[item]["judgment"],
                "second": second[item]["judgment"],
                "first_note": first[item].get("note", ""),
                "second_note": second[item].get("note", ""),
            }
            for item in both
            if first[item]["judgment"] != second[item]["judgment"]
        ],
    }
