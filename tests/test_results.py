"""The search result format."""

from __future__ import annotations

import pytest

from unnamed import db
from unnamed.rag.results import build_results, court_label, get_case

FULL_TEXT = "Opening words. The passage that matched. Closing words."
PASSAGE = "The passage that matched."


@pytest.fixture
def conn(tmp_path):
    path = tmp_path / "test.db"
    db.init_db(path)
    with db.session(path) as connection:
        connection.execute(
            "INSERT INTO cases (case_id, case_name, reporter_cite, court, decision_date, "
            "full_text, content_hash) VALUES ('c1', 'A v. B', '1 F.3d 2', "
            "'United States Court of Appeals for the Fifth Circuit', '1999-01-02', ?, 'h')",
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


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("Supreme Court of the United States", "U.S."),
        ("United States Court of Appeals for the First Circuit", "1st Cir."),
        ("United States Court of Appeals for the Second Circuit", "2d Cir."),
        ("United States Court of Appeals for the Third Circuit", "3d Cir."),
        ("United States Court of Appeals for the Eleventh Circuit", "11th Cir."),
        ("United States Court of Appeals for the District of Columbia Circuit", "D.C. Cir."),
        ("United States Court of Appeals for the Federal Circuit", "Fed. Cir."),
        ("United States District Court for the Southern District of New York", "S.D.N.Y."),
        ("United States District Court for the Western District of Pennsylvania", "W.D. Pa."),
        ("United States District Court for the District of Colorado", "D. Colo."),
        ("United States District Court for the District of New Jersey", "D.N.J."),
        ("United States District Court for the District of Columbia", "D.D.C."),
        ("United States District Court for the Northern District of West Virginia", "N.D. W. Va."),
        (
            "United States Bankruptcy Court for the Northern District of Illinois",
            "Bankr. N.D. Ill.",
        ),
        ("United States Bankruptcy Appellate Panel for the First Circuit", "B.A.P. 1st Cir."),
        ("United States Court of Claims", "Ct. Cl."),
        ("United States Tax Court", "T.C."),
        ("United States Court of International Trade", "Ct. Int'l Trade"),
    ],
)
def test_court_names_become_citation_form(name, label):
    assert court_label(name) == label


def test_unrecognized_court_keeps_its_stored_name():
    assert court_label("Court of Somewhere") == "Court of Somewhere"
    assert court_label("United States District Court for the District of Atlantis") == (
        "United States District Court for the District of Atlantis"
    )


def test_missing_court_stays_missing():
    assert court_label(None) is None


def test_results_and_cases_carry_the_court_label(conn):
    result = build_results(conn, [("c1:p:0000", 0.5)])[0]
    assert result.case.court.endswith("Fifth Circuit")
    assert result.model_dump()["case"]["court_label"] == "5th Cir."
    assert get_case(conn, "c1").model_dump()["court_label"] == "5th Cir."


def test_passage_not_located_in_the_opinion_has_no_offsets(conn):
    conn.execute(
        "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, text, chunk_hash) "
        "VALUES ('c1:p:0002', 'c1', 'p', 2, 'Elsewhere.', 'h3')"
    )
    result = build_results(conn, [("c1:p:0002", 0.5)])[0]
    assert result.char_start is None
    assert result.char_end is None


def test_case_without_an_opinion_has_no_text(conn):
    conn.execute("INSERT INTO cases (case_id, case_name) VALUES ('c2', 'C v. D')")
    assert get_case(conn, "c2").full_text is None
