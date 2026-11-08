"""Write and check the test question set.

Each answerable question lists the cases that answer it. Candidates come from both
BM25 and the trained retriever, interleaved, so the answer key isn't built only
from what one retriever finds; that would make that retriever look better than it
is. Cases can also be found by name.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unnamed.rag.results import build_results, court_label
from unnamed.rag.retriever import Retriever

# The proposal plans 50 questions, some unanswerable.
TARGET_QUESTIONS = 50
UNANSWERABLE_RANGE = (10, 15)


@dataclass
class Candidate:
    case_id: str
    case_name: str | None
    reporter_cite: str | None
    court: str | None
    year: str | None
    passage: str | None
    found_by: list[str] = field(default_factory=list)

    def line(self) -> str:
        details = " ".join(filter(None, (court_label(self.court), self.year)))
        name = ", ".join(filter(None, (self.case_name or "Unknown case", self.reporter_cite)))
        return f"{name} ({details})" if details else name


def candidate_cases(
    question: str, retrievers: dict[str, Retriever], conn: sqlite3.Connection, top_k: int
) -> list[Candidate]:
    """Cases found by any retriever, one per case, taking turns between retrievers."""
    ranked = {
        name: build_results(conn, retriever.search(question, top_k))
        for name, retriever in retrievers.items()
    }
    by_case: dict[str, Candidate] = {}
    for rank in range(top_k):
        for name, results in ranked.items():
            if rank >= len(results):
                continue
            result = results[rank]
            candidate = by_case.get(result.case.case_id)
            if candidate is None:
                by_case[result.case.case_id] = Candidate(
                    case_id=result.case.case_id,
                    case_name=result.case.case_name,
                    reporter_cite=result.case.reporter_cite,
                    court=result.case.court,
                    year=(result.case.decision_date or "")[:4] or None,
                    passage=result.text,
                    found_by=[name],
                )
            elif name not in candidate.found_by:
                candidate.found_by.append(name)
    return list(by_case.values())


def find_cases(conn: sqlite3.Connection, text: str, limit: int = 10) -> list[Candidate]:
    """Cases whose name or citation contains ``text``."""
    pattern = f"%{text.strip()}%"
    rows = conn.execute(
        """
        SELECT case_id, case_name, reporter_cite, court, decision_date FROM cases
        WHERE case_name LIKE ? OR reporter_cite LIKE ?
        ORDER BY case_name LIMIT ?
        """,
        (pattern, pattern, limit),
    ).fetchall()
    return [
        Candidate(
            case_id=row["case_id"],
            case_name=row["case_name"],
            reporter_cite=row["reporter_cite"],
            court=row["court"],
            year=(row["decision_date"] or "")[:4] or None,
            passage=None,
            found_by=["name"],
        )
        for row in rows
    ]


def read_records(path: Path) -> list[dict[str, Any]]:
    """Every record in the file, unvalidated; an absent file is an empty set."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(question: str) -> str:
    return " ".join(re.findall(r"\w+", question.lower()))


def next_id(records: list[dict[str, Any]]) -> str:
    numbers = [
        int(match[1])
        for record in records
        if (match := re.fullmatch(r"q(\d+)", str(record.get("id", ""))))
    ]
    return f"q{max(numbers, default=0) + 1:03d}"


def append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def check_questions(path: Path, conn: sqlite3.Connection) -> dict[str, Any]:
    """Errors make the set unusable; warnings are worth fixing before the experiments."""
    errors: list[str] = []
    warnings: list[str] = []
    if not path.exists():
        return {"errors": [f"{path} does not exist"], "warnings": [], "counts": {}}

    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"line {lineno}: invalid JSON ({exc})")

    known = {row["case_id"] for row in conn.execute("SELECT case_id FROM cases")}
    seen_ids: set[str] = set()
    seen_questions: dict[str, str] = {}
    for record in records:
        label = str(record.get("id") or record.get("question", "?"))[:40]
        if not str(record.get("question", "")).strip():
            errors.append(f"{label}: no question text")
            continue
        if record.get("id") in seen_ids:
            errors.append(f"{label}: duplicate id")
        seen_ids.add(record.get("id"))
        key = normalize(record["question"])
        if key in seen_questions:
            errors.append(f"{label}: same question as {seen_questions[key]}")
        seen_questions[key] = label
        relevant = record.get("relevant_case_ids", [])
        if not isinstance(relevant, list):
            errors.append(f"{label}: relevant_case_ids must be a list")
            continue
        unknown = [case_id for case_id in relevant if str(case_id) not in known]
        if unknown:
            errors.append(f"{label}: cases not in the database: {unknown}")

    answerable = sum(bool(r.get("relevant_case_ids")) for r in records)
    unanswerable = len(records) - answerable
    splits = [r.get("split") for r in records]
    if len(records) < TARGET_QUESTIONS:
        warnings.append(f"{len(records)} questions; the proposal plans {TARGET_QUESTIONS}")
    low, high = UNANSWERABLE_RANGE
    if not low <= unanswerable <= high:
        warnings.append(f"{unanswerable} unanswerable; aim for {low}-{high}")
    if any(splits) and not all(splits):
        warnings.append("some questions have no split; the split can't be redone quietly")
    if not any(splits):
        warnings.append("not split yet; run `unnamed eval split-gold` once the set is final")
    return {
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "questions": len(records),
            "answerable": answerable,
            "unanswerable": unanswerable,
            "dev": splits.count("dev"),
            "test": splits.count("test"),
        },
    }
