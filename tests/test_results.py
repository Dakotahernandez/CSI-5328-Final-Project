"""The search result format."""

from __future__ import annotations

import pytest

from unnamed import db
from unnamed.rag.results import build_results, get_case

FULL_TEXT = "Opening words. The passage that matched. Closing words."
PASSAGE = "The passage that matched."


@pytest.fixture
def conn(tmp_path):
    path = tmp_path / "test.db"
    db.init_db(path)
    with db.session(path) as connection:
        connection.execute(
            "INSERT INTO cases (case_id, case_name, reporter_cite, court, decision_date, "
            "full_text, content_hash) VALUES ('c1', 'A v. B', '1 F.3d 2', 'ca5', '1999-01-02', "
            "?, 'h')",
            (FULL_TEXT,),
        )
        start = FULL_TEXT.index(PASSAGE)
        connection.executemany(
            "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, char_start, "
            "char_end, text, chunk_hash) VALUES (?, 'c1', 'p', ?, ?, ?, ?, ?)",
            [
                ("c1:p:0000", 0, start, start + len(PASSAGE), PASSAGE, "h1"),
                ("c1:p:0001", 1, 0, 14, FULL_TEXT[:14], "h2"),
            ],
        )
        connection.commit()
        yield connection


def test_results_keep_the_retriever_order(conn):
    results = build_results(conn, [("c1:p:0001", 0.9), ("c1:p:0000", 0.4)])
    assert [r.passage_id for r in results] == ["c1:p:0001", "c1:p:0000"]
    assert [r.rank for r in results] == [1, 2]
    assert [r.score for r in results] == [0.9, 0.4]


def test_result_carries_passage_and_case(conn):
    result = build_results(conn, [("c1:p:0000", 0.5)])[0]
    assert result.text == PASSAGE
    assert result.case.case_id == "c1"
    assert result.case.case_name == "A v. B"
    assert result.case.reporter_cite == "1 F.3d 2"


def test_offsets_locate_the_passage_in_the_whole_case(conn):
    result = build_results(conn, [("c1:p:0000", 0.5)])[0]
    case = get_case(conn, result.case.case_id)
    assert case.full_text[result.char_start : result.char_end] == result.text


def test_two_passages_from_one_case_stay_separate(conn):
    results = build_results(conn, [("c1:p:0000", 0.5), ("c1:p:0001", 0.4)])
    assert len(results) == 2
    assert results[0].case.case_id == results[1].case.case_id


def test_no_hits_means_no_results(conn):
    assert build_results(conn, []) == []


def test_hit_missing_from_database_raises(conn):
    with pytest.raises(ValueError, match="not in the database"):
        build_results(conn, [("gone", 0.5)])


def test_unknown_case_returns_none(conn):
    assert get_case(conn, "missing") is None
