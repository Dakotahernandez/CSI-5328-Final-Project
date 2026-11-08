"""Writing and checking the test question set."""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from unnamed import db
from unnamed.cli import app
from unnamed.eval.questions import (
    candidate_cases,
    check_questions,
    find_cases,
    next_id,
    read_records,
)
from unnamed.rag import retriever as retriever_module

runner = CliRunner()


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "test.db"
    db.init_db(path)
    with db.session(path) as conn:
        conn.executemany(
            "INSERT INTO cases (case_id, case_name, reporter_cite, court, decision_date) "
            "VALUES (?, ?, ?, 'Supreme Court of the United States', ?)",
            [
                ("1", "Miranda v. Arizona", "384 U.S. 436", "1966-06-13"),
                ("2", "Crawford v. Washington", "541 U.S. 36", "2004-03-08"),
                ("3", "Terry v. Ohio", "392 U.S. 1", "1968-06-10"),
            ],
        )
        conn.executemany(
            "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, text, chunk_hash) "
            "VALUES (?, ?, 'p', 0, ?, ?)",
            [
                ("1_0", "1", "Warnings before custodial interrogation are required.", "a"),
                ("2_0", "2", "Testimonial hearsay requires confrontation.", "b"),
                ("3_0", "3", "A stop and frisk needs reasonable suspicion.", "c"),
            ],
        )
    return path


class Fixed:
    def __init__(self, hits):
        self.hits = hits

    def search(self, question, top_k):
        return self.hits[:top_k]


def test_candidates_take_turns_and_merge_cases(database):
    retrievers = {
        "BM25": Fixed([("1_0", 2.0), ("2_0", 1.0)]),
        "trained": Fixed([("3_0", 0.9), ("1_0", 0.8)]),
    }
    with db.session(database, read_only=True) as conn:
        found = candidate_cases("question", retrievers, conn, 10)
    assert [c.case_id for c in found] == ["1", "3", "2"]
    assert found[0].found_by == ["BM25", "trained"]
    assert found[0].line() == "Miranda v. Arizona, 384 U.S. 436 (U.S. 1966)"


def test_cases_can_be_found_by_name_or_citation(database):
    with db.session(database, read_only=True) as conn:
        assert [c.case_id for c in find_cases(conn, "crawford")] == ["2"]
        assert [c.case_id for c in find_cases(conn, "392 U.S.")] == ["3"]
        assert find_cases(conn, "nothing like this") == []


def test_ids_continue_from_the_highest():
    assert next_id([]) == "q001"
    assert next_id([{"id": "q007"}, {"id": "q002"}, {"id": "other"}]) == "q008"


def _write(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def test_check_catches_unusable_records(database, tmp_path):
    path = tmp_path / "q.jsonl"
    _write(path, [
        {"id": "q001", "question": "What does Miranda require?", "relevant_case_ids": ["1"]},
        {"id": "q001", "question": "What does miranda require", "relevant_case_ids": ["99"]},
        {"id": "q003", "question": "  ", "relevant_case_ids": []},
    ])
    with db.session(database, read_only=True) as conn:
        report = check_questions(path, conn)
    text = " ".join(report["errors"])
    assert "duplicate id" in text and "same question" in text
    assert "not in the database" in text and "no question text" in text


def test_check_warns_about_size_and_mix(database, tmp_path):
    path = tmp_path / "q.jsonl"
    _write(path, [{"id": "q001", "question": "What does Miranda require?",
                   "relevant_case_ids": ["1"]}])
    with db.session(database, read_only=True) as conn:
        report = check_questions(path, conn)
    assert report["errors"] == []
    assert report["counts"] == {
        "questions": 1, "answerable": 1, "unanswerable": 0, "dev": 0, "test": 0,
    }
    assert any("proposal plans 50" in w for w in report["warnings"])
    assert any("unanswerable" in w for w in report["warnings"])


def _cli(database, questions, *args, input=None):
    return runner.invoke(
        app,
        ["--set", f"paths.database={database}", "--set", "retrieval.dense_model=/missing/model",
         *args, "--questions", str(questions)],
        input=input,
    )


def test_add_questions_saves_picks_unanswerable_and_name_lookups(database, tmp_path):
    questions = tmp_path / "q.jsonl"
    typed = "\n".join([
        "What warnings come before custodial interrogation?", "find crawford", "1,2",
        "How do I register a trademark in Canada?", "none",
        "What warnings come before custodial interrogation?",
        "A question to skip", "skip",
        "",
    ]) + "\n"
    result = _cli(database, questions, "eval", "add-questions", input=typed)
    assert result.exit_code == 0, result.stdout
    records = read_records(questions)
    assert [r["id"] for r in records] == ["q001", "q002"]
    assert records[0]["relevant_case_ids"] == ["1", "2"]
    assert records[1]["relevant_case_ids"] == []
    assert "already in the set" in result.stdout
    assert "BM25 only" in result.stdout


def test_add_questions_rejects_out_of_range_picks(database, tmp_path):
    questions = tmp_path / "q.jsonl"
    typed = "What warnings come before custodial interrogation?\n99\n1\n\n"
    result = _cli(database, questions, "eval", "add-questions", input=typed)
    assert result.exit_code == 0, result.stdout
    assert "Enter numbers from 1 to" in result.stdout
    assert read_records(questions)[0]["relevant_case_ids"] == ["1"]


def test_check_questions_command_fails_on_errors(database, tmp_path):
    questions = tmp_path / "q.jsonl"
    _write(questions, [{"id": "q001", "question": "Q?", "relevant_case_ids": ["99"]}])
    result = _cli(database, questions, "eval", "check-questions")
    assert result.exit_code == 1
    assert "not in the database" in result.stdout


def test_set_rejects_a_missing_equals_sign():
    result = runner.invoke(app, ["--set", "retrieval.mode", "config", "validate"])
    assert result.exit_code != 0


def test_set_overrides_a_nested_setting():
    result = runner.invoke(app, ["--set", "retrieval.top_k=3", "config", "show", "retrieval"])
    assert result.exit_code == 0
    assert '"top_k": 3' in result.stdout


class FakeModel:
    calls = 0

    def __init__(self, name, **kwargs):
        pass

    def encode(self, texts, **kwargs):
        type(self).calls += 1
        return np.array([[float(len(text)), 1.0] for text in texts])


def test_passage_vectors_are_cached_and_reused(tmp_path, monkeypatch):
    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeModel)
    FakeModel.calls = 0
    passages = [("a", "one"), ("b", "three")]
    first = retriever_module.DenseRetriever("m", passages, cache_dir=tmp_path)
    second = retriever_module.DenseRetriever("m", passages, cache_dir=tmp_path)
    assert FakeModel.calls == 1
    assert np.array_equal(first._vectors, second._vectors)
    retriever_module.DenseRetriever("m", [("a", "one"), ("b", "changed")], cache_dir=tmp_path)
    assert FakeModel.calls == 2
    assert len(list(tmp_path.glob("dense_*.npy"))) == 2
