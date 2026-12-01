"""Block an answer that rests on a case the Supreme Court has since overruled.

The other checks confirm a source was retrieved, not that it is still good law: an
answer built on Chevron cites a real passage and passes them all. This check needs an
``overruled`` table (written by scripts/extend_corpus.py from the Constitution
Annotated's table of overruled decisions). A database without one, like the 2016
corpus, gets no overruled check, so its results are unchanged.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping

from unnamed.config import Config
from unnamed.rag.results import SearchResult
from unnamed.verify.checks import CheckProblem, expand_marker_lists


def load_overruled(conn: sqlite3.Connection, *, include_partial: bool = False) -> dict[str, str]:
    """Each overruled case in the database, by case_id, with the reason to show.

    Decisions overruled only "in part" are left out unless ``include_partial``: most of
    such a case is still good law (Monroe v. Pape, Fay v. Noia), so citing it is not
    wrong in itself. Returns nothing when the table is missing.
    """
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'overruled'"
    ).fetchone()
    if not exists:
        return {}
    rows = conn.execute(
        "SELECT case_id, overruling_case, year, note FROM overruled "
        "WHERE case_id IS NOT NULL ORDER BY year"
    ).fetchall()
    reasons: dict[str, str] = {}
    for case_id, overruling_case, year, note in rows:
        if note and not include_partial:
            continue
        # A case overruled twice keeps the first (earliest) overruling.
        reasons.setdefault(case_id, f"cites a case overruled by {overruling_case} ({year})")
    return reasons


def overruled_for(cfg: Config, conn: sqlite3.Connection) -> dict[str, str]:
    """The overruled cases the configured check should block, or none when it is off."""
    if not cfg.verify.overruled.enabled:
        return {}
    return load_overruled(conn, include_partial=cfg.verify.overruled.include_partial)


def overruled_problems(
    answer: str,
    sources: list[SearchResult],
    marker_pattern: str,
    overruled: Mapping[str, str],
) -> list[CheckProblem]:
    """One problem per overruled case among the passages the answer cites."""
    if not overruled:
        return []
    case_of = {source.passage_id: source.case.case_id for source in sources}
    cited = {
        case_of[marker]
        for marker in re.findall(marker_pattern, expand_marker_lists(answer))
        if marker in case_of
    }
    return [
        CheckProblem(kind="overruled", text=overruled[case_id])
        for case_id in sorted(cited)
        if case_id in overruled
    ]
