"""Judging a sheet one answer at a time: duplicates are judged once, and work is saved."""

from __future__ import annotations

import csv

import pytest
from typer.testing import CliRunner

from unnamed.cli import app
from unnamed.config import load_config
from unnamed.eval.generation import SHEET_FIELDS
from unnamed.eval.judging import group_rows, read_sheet, record, split_sources, write_sheet

PATTERN = load_config().verify.citation_markers.pattern
SOURCES = "[10_1] A v. B, 1 U.S. 1\nHearsay is a statement.\n\n[20_2] C v. D, 2 U.S. 2\nOther text."

runner = CliRunner()


def _row(item, question="What is hearsay?", answer="A statement [10_1].", sources=SOURCES):
    return {"item": item, "question": question, "answer": answer, "sources": sources,
            "judgment": "", "judge": "", "note": ""}


@pytest.fixture
def sheet(tmp_path):
    path = tmp_path / "sheet.csv"
    rows = [_row("A0001"), _row("A0002", answer="Something else [20_2]."), _row("A0003")]
    write_sheet(path, rows)
    return path


def test_same_answer_on_two_rows_is_one_group(sheet):
    groups = group_rows(read_sheet(sheet))
    assert [[row["item"] for row in group.rows] for group in groups] == [
        ["A0001", "A0003"], ["A0002"],
    ]


def test_recording_fills_every_row_of_the_group(sheet):
    rows = read_sheet(sheet)
    groups = group_rows(rows)
    record(groups[0], "partial", "DH", "misses a limit")
    write_sheet(sheet, rows)
    saved = {row["item"]: row for row in read_sheet(sheet)}
    assert saved["A0001"]["judgment"] == saved["A0003"]["judgment"] == "partial"
    assert saved["A0003"]["judge"] == "DH" and saved["A0003"]["note"] == "misses a limit"
    assert saved["A0002"]["judgment"] == ""
    assert groups[0].judged and not groups[1].judged


def test_unknown_judgment_is_refused(sheet):
    with pytest.raises(ValueError, match="judgment must be"):
        record(group_rows(read_sheet(sheet))[0], "fine", "DH", "")


def test_a_file_that_is_not_a_sheet_is_refused(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a judging sheet"):
        read_sheet(path)


def test_cited_sources_are_separated_from_the_rest():
    cited, others = split_sources(SOURCES, "A statement [10_1].", PATTERN)
    assert [block.splitlines()[0] for block in cited] == ["[10_1] A v. B, 1 U.S. 1"]
    assert [block.splitlines()[0] for block in others] == ["[20_2] C v. D, 2 U.S. 2"]


def test_sources_cited_in_one_bracket_are_both_found():
    cited, others = split_sources(SOURCES, "A statement [10_1, 20_2].", PATTERN)
    assert len(cited) == 2 and others == []


def test_an_answer_with_no_retrieval_has_no_cited_sources():
    cited, others = split_sources("(none: this answer used no retrieval)", "See A v. B.", PATTERN)
    assert cited == [] and others == ["(none: this answer used no retrieval)"]


def test_judge_command_saves_each_answer_and_resumes(sheet):
    # Correct with no note, then quit before the second answer.
    result = runner.invoke(app, ["eval", "judge", str(sheet), "--judge", "DH"], input="c\n\nq\n")
    assert result.exit_code == 0, result.stdout
    assert "2 distinct answers on 3 rows; 0 already judged" in result.stdout
    saved = {row["item"]: row["judgment"] for row in read_sheet(sheet)}
    assert saved == {"A0001": "correct", "A0002": "", "A0003": "correct"}

    # Picking up again shows only what is left; a wrong key asks again.
    result = runner.invoke(
        app, ["eval", "judge", str(sheet), "--judge", "DH"], input="x\nw\noutdated\n"
    )
    assert result.exit_code == 0, result.stdout
    assert "1 already judged" in result.stdout and "0 of 2 left" in result.stdout
    saved = {row["item"]: row for row in read_sheet(sheet)}
    assert saved["A0002"]["judgment"] == "wrong" and saved["A0002"]["note"] == "outdated"


def test_judge_command_limit_keeps_to_the_first_answers(sheet):
    result = runner.invoke(
        app, ["eval", "judge", str(sheet), "--judge", "JJ", "--limit", "1"], input="p\n\n"
    )
    assert result.exit_code == 0, result.stdout
    assert "1 distinct answers on 2 rows" in result.stdout
    assert {row["item"]: row["judgment"] for row in read_sheet(sheet)}["A0002"] == ""


def test_sheet_keeps_its_columns_and_order(sheet):
    with sheet.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == SHEET_FIELDS
        assert [row["item"] for row in reader] == ["A0001", "A0002", "A0003"]
