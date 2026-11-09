"""Writing a plain question for each training paragraph."""

from __future__ import annotations

import json

import pytest

from unnamed.train.questions import clean_question, read_questions, write_questions


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Can police search my car?", "Can police search my car?"),
        ("Question: Can a landlord keep my deposit?\n", "Can a landlord keep my deposit?"),
        ("**Can my employer read my email?**", "Can my employer read my email?"),
        ('"Is a verbal contract binding?"', "Is a verbal contract binding?"),
        ("Police may search a car with probable cause.", None),
        ("Why?", None),
        ("What did the court hold in Smith v. Jones?", None),
        ("Does 384 U.S. 436 require warnings?", None),
        ("", None),
    ],
)
def test_clean_question(reply, expected):
    assert clean_question(reply) == expected


def _rows(path, count):
    path.write_text(
        "\n".join(json.dumps({"docid": f"d{i}", "gold_text": f"Paragraph {i}."})
                  for i in range(count)) + "\n"
    )


def test_questions_are_written_per_row_and_bad_replies_kept_as_none(tmp_path):
    rows, out = tmp_path / "rows.jsonl", tmp_path / "q.jsonl"
    _rows(rows, 5)
    seen = []

    def generate_many(prompts):
        seen.extend(prompts)
        return ["Is this question number one?" if "Paragraph 1." in p else "not a question"
                for p in prompts]

    summary = write_questions(rows, out, generate_many, paragraph_chars=100, batch_size=2)
    assert summary == {"rows": 5, "usable_questions": 1, "rejected": 4}
    assert read_questions(out) == {1: "Is this question number one?"}
    assert len(seen) == 5 and "Paragraph 3." in seen[3]


def test_a_stopped_run_resumes_without_repeating_rows(tmp_path):
    rows, out = tmp_path / "rows.jsonl", tmp_path / "q.jsonl"
    _rows(rows, 6)

    def fails_after_first_batch(prompts):
        if fails_after_first_batch.calls:
            raise RuntimeError("stopped")
        fails_after_first_batch.calls += 1
        return ["Is this a usable question?"] * len(prompts)

    fails_after_first_batch.calls = 0
    with pytest.raises(RuntimeError):
        write_questions(rows, out, fails_after_first_batch, paragraph_chars=100, batch_size=4)
    assert len(read_questions(out)) == 4
    asked = []

    def finish(prompts):
        asked.extend(prompts)
        return ["Is this a usable question?"] * len(prompts)

    summary = write_questions(rows, out, finish, paragraph_chars=100, batch_size=4)
    assert len(asked) == 2
    assert summary["usable_questions"] == 6
