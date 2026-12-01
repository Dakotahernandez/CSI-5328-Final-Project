"""The overruled-case check: on only when the database has an overruled table."""

from __future__ import annotations

import sqlite3

from unnamed.config import load_config
from unnamed.rag.pipeline import answer_question
from unnamed.rag.results import CaseSummary, SearchResult
from unnamed.verify.overruled import load_overruled, overruled_problems

CFG = load_config()
PATTERN = CFG.verify.citation_markers.pattern
REFUSAL = CFG.train.generator.refusal


def _source(passage_id, case_id, name):
    return SearchResult(
        rank=1, score=1.0, passage_id=passage_id,
        text="Courts defer to an agency's reasonable reading of an ambiguous statute.",
        char_start=None, char_end=None,
        case=CaseSummary(
            case_id=case_id, case_name=name, reporter_cite=None, court=None,
            decision_date=None,
        ),
    )


SOURCES = [_source("837_1", "chevron", "Chevron v. NRDC"), _source("12_2", "other", "A v. B")]
OVERRULED = {"chevron": "cites a case overruled by Loper Bright Enterprises v. Raimondo (2024)"}


class Model:
    def __init__(self, reply):
        self.reply = reply

    def generate(self, _prompt):
        return self.reply


def _ask(reply, overruled, use_checks=True):
    return answer_question(
        "Do courts defer to agencies?", Model(reply), lambda _q: SOURCES,
        refusal=REFUSAL, marker_pattern=PATTERN, use_checks=use_checks, overruled=overruled,
    )


def _db(with_table: bool) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    if with_table:
        conn.execute(
            "CREATE TABLE overruled (overruled_case TEXT, overruled_cite TEXT, "
            "overruling_case TEXT, overruling_cite TEXT, year INTEGER, note TEXT, case_id TEXT)"
        )
        conn.executemany(
            "INSERT INTO overruled VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("Chevron", "467 U.S. 837", "Loper Bright Enterprises v. Raimondo",
                 "603 U.S. 369", 2024, "", "chevron"),
                ("Monroe v. Pape", "365 U.S. 167", "Monell", "436 U.S. 658", 1978, "in part",
                 "monroe"),
                ("Not here", "1 U.S. 1", "X v. Y", "2 U.S. 2", 1900, "", None),
            ],
        )
    return conn


def test_answer_citing_an_overruled_case_is_blocked_with_the_reason():
    result = _ask("Courts defer to reasonable agency readings [837_1].", OVERRULED)
    assert result.status == "blocked"
    assert result.answer is None
    assert [(p.kind, p.text) for p in result.problems] == [
        ("overruled", OVERRULED["chevron"])
    ]


def test_answer_citing_other_passages_is_shown():
    result = _ask("Courts defer to reasonable agency readings [12_2].", OVERRULED)
    assert result.status == "answered"


def test_without_a_table_nothing_changes():
    result = _ask("Courts defer to reasonable agency readings [837_1].", {})
    assert result.status == "answered"
    assert load_overruled(_db(with_table=False)) == {}


def test_recorded_but_not_blocked_when_checks_are_off():
    result = _ask("Courts defer [837_1].", OVERRULED, use_checks=False)
    assert result.status == "answered"
    assert [p.kind for p in result.problems] == ["overruled"]


def test_marker_lists_count_each_passage():
    problems = overruled_problems("Courts defer [12_2, 837_1].", SOURCES, PATTERN, OVERRULED)
    assert len(problems) == 1


def test_partial_overrulings_are_skipped_unless_asked_for():
    conn = _db(with_table=True)
    assert load_overruled(conn) == {
        "chevron": "cites a case overruled by Loper Bright Enterprises v. Raimondo (2024)"
    }
    assert set(load_overruled(conn, include_partial=True)) == {"chevron", "monroe"}
