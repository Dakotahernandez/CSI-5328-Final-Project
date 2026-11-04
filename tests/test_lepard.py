"""Loading LePaRD passages and CLERC opinions."""

from __future__ import annotations

import csv
import gzip
import json

import pytest

from unnamed import db
from unnamed.data.lepard import find_passage, load_full_text, load_passages, reporter_cite
from unnamed.rag.bm25 import Bm25Index

FIELDS = ["source_id", "source_name", "source_court", "source_date", "source_cite", "passage_id"]
ROWS = [
    ["10", "A v. B", "Court X", "1999-01-02", "A v. B, 165 F.3d 1062 (1999)", "10_0"],
    ["10", "A v. B", "Court X", "1999-01-02", "A v. B, 165 F.3d 1062 (1999)", "10_0"],
    ["10", "A v. B", "Court X", "1999-01-02", "A v. B, 165 F.3d 1062 (1999)", "10_1"],
    ["20", "C v. D", "Court Y", "2001-05-06", "C v. D, 5 U.S. 137 (2001)", "20_0"],
]
TEXTS = {"10_0": " The first  passage.", "10_1": "Not in the opinion.", "20_0": "Third one."}


@pytest.fixture
def conn(tmp_path):
    rows = tmp_path / "rows.csv.gz"
    with gzip.open(rows, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(ROWS)
    passages = tmp_path / "passages.json"
    passages.write_text(json.dumps({"meta": "m", "data": TEXTS}))
    path = tmp_path / "test.db"
    db.init_db(path)
    with db.session(path) as connection:
        yield connection, rows, passages


def test_each_case_and_passage_is_stored_once(conn):
    connection, rows, passages = conn
    assert load_passages(connection, rows, passages) == {"cases": 2, "passages": 3}
    assert db.table_counts(connection)["cases"] == 2
    assert db.table_counts(connection)["chunks"] == 3


def test_loading_twice_changes_nothing(conn):
    connection, rows, passages = conn
    load_passages(connection, rows, passages)
    load_passages(connection, rows, passages)
    assert db.table_counts(connection)["chunks"] == 3


def test_case_details_come_from_lepard(conn):
    connection, rows, passages = conn
    load_passages(connection, rows, passages)
    case = connection.execute("SELECT * FROM cases WHERE case_id = '10'").fetchone()
    assert case["case_name"] == "A v. B"
    assert case["reporter_cite"] == "165 F.3d 1062"
    assert case["court"] == "Court X"
    assert case["full_text"] is None


def test_full_text_keeps_only_wanted_cases_and_locates_passages(conn):
    connection, rows, passages = conn
    load_passages(connection, rows, passages)
    summary = load_full_text(
        connection,
        [b"99\tUnrelated opinion.\n", b"10\tIntro. The first passage. End.\n"],
    )
    assert summary == {"cases_wanted": 2, "cases_found": 1, "passages_located": 1}
    assert db.table_counts(connection)["cases"] == 2
    case = connection.execute("SELECT full_text FROM cases WHERE case_id = '10'").fetchone()
    assert case["full_text"] == "Intro. The first passage. End."
    found = connection.execute("SELECT * FROM chunks WHERE chunk_id = '10_0'").fetchone()
    assert case["full_text"][found["char_start"] : found["char_end"]] == "The first passage."
    lost = connection.execute("SELECT * FROM chunks WHERE chunk_id = '10_1'").fetchone()
    assert lost["char_start"] is None


def test_reader_stops_once_every_case_is_found(conn):
    connection, rows, passages = conn
    load_passages(connection, rows, passages)
    seen = []

    def lines():
        for line in [b"10\tOne.\n", b"20\tTwo.\n", b"30\tNever needed.\n"]:
            seen.append(line)
            yield line

    load_full_text(connection, lines())
    assert len(seen) == 3  # The third is read, then the loop sees nothing is missing.
    assert db.table_counts(connection)["cases"] == 2


@pytest.mark.parametrize(
    ("name", "cite", "expected"),
    [
        ("A v. B", "A v. B, 165 F.3d 1062 (1999)", "165 F.3d 1062"),
        ("A, Inc. v. B", "A, Inc. v. B, 12 U.S. 3 (1900)", "12 U.S. 3"),
        ("Other", "Different Name, 7 F.2d 8 (1950)", "7 F.2d 8"),
    ],
)
def test_reporter_cite(name, cite, expected):
    assert reporter_cite(name, cite) == expected


def test_find_passage_tolerates_whitespace():
    assert find_passage("two words", "one two\n words three") == (4, 14)
    assert find_passage("absent", "one two") is None
    assert find_passage("   ", "one two") is None


def test_bm25_ranks_the_matching_passage_first():
    index = Bm25Index([
        ("a", "hearsay is an out of court statement"),
        ("b", "the contract was signed in March"),
        ("c", "damages were limited by the statute"),
        ("d", "the appeal was dismissed as moot"),
    ])
    assert index.search("What is hearsay?", 2)[0][0] == "a"


def test_bm25_is_empty_for_unknown_words_and_empty_index():
    index = Bm25Index([("a", "hearsay statement"), ("b", "contract"), ("c", "damages")])
    assert index.search("zebra", 5) == []
    assert index.search("???", 5) == []
    assert Bm25Index([]).search("hearsay", 5) == []


def test_stopwords_do_not_decide_the_ranking():
    passages = [
        ("hearsay", "hearsay is an out of court statement"),
        ("what1", "what it means and what it says is what it means"),
        ("what2", "what the statute says is what it means"),
        ("other", "the appeal was dismissed as moot"),
    ]
    index = Bm25Index(passages, stopwords={"what", "is"})
    assert [hit for hit, _ in index.search("What is hearsay?", 5)] == ["hearsay"]
    assert index.search("What is", 5) == []
