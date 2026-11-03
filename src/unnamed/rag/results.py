"""The search result format.

Search ranks passages. Each result also names its case, so a reader can open
the whole opinion, while generation and the quote check see only the passage.
A score orders one search's results; it does not show that a passage is right,
and scores from different retrievers are not comparable.
"""

from __future__ import annotations

import sqlite3

from pydantic import BaseModel


class CaseSummary(BaseModel):
    case_id: str
    case_name: str | None
    reporter_cite: str | None
    court: str | None
    decision_date: str | None


class CaseDetail(CaseSummary):
    full_text: str


class SearchResult(BaseModel):
    rank: int
    score: float
    passage_id: str
    text: str
    # Offsets into CaseDetail.full_text, so the GUI can highlight the passage.
    char_start: int
    char_end: int
    case: CaseSummary


class SearchResponse(BaseModel):
    question: str
    results: list[SearchResult]


def _summary(row: sqlite3.Row) -> CaseSummary:
    return CaseSummary(
        case_id=row["case_id"],
        case_name=row["case_name"],
        reporter_cite=row["reporter_cite"],
        court=row["court"],
        decision_date=row["decision_date"],
    )


def build_results(conn: sqlite3.Connection, hits: list[tuple[str, float]]) -> list[SearchResult]:
    """Turn a retriever's ranked ``(chunk_id, score)`` hits into results.

    A hit with no stored passage means the index and database are out of sync,
    so it raises rather than quietly dropping a result and shifting the ranks.
    """
    if not hits:
        return []
    placeholders = ", ".join("?" for _ in hits)
    rows = conn.execute(
        f"""
        SELECT chunks.chunk_id, chunks.text, chunks.char_start, chunks.char_end,
               cases.case_id, cases.case_name, cases.reporter_cite, cases.court,
               cases.decision_date
        FROM chunks JOIN cases ON cases.case_id = chunks.case_id
        WHERE chunks.chunk_id IN ({placeholders})
        """,
        [chunk_id for chunk_id, _ in hits],
    ).fetchall()
    by_id = {row["chunk_id"]: row for row in rows}

    results: list[SearchResult] = []
    for rank, (chunk_id, score) in enumerate(hits, 1):
        row = by_id.get(chunk_id)
        if row is None:
            raise ValueError(f"Search hit {chunk_id!r} is not in the database")
        results.append(
            SearchResult(
                rank=rank,
                score=score,
                passage_id=chunk_id,
                text=row["text"],
                char_start=row["char_start"],
                char_end=row["char_end"],
                case=_summary(row),
            )
        )
    return results


def get_case(conn: sqlite3.Connection, case_id: str) -> CaseDetail | None:
    """Fetch one whole case, or None if it is not stored."""
    row = conn.execute(
        """
        SELECT case_id, case_name, reporter_cite, court, decision_date, full_text
        FROM cases WHERE case_id = ?
        """,
        (case_id,),
    ).fetchone()
    if row is None:
        return None
    return CaseDetail(**_summary(row).model_dump(), full_text=row["full_text"])
