"""Scoring answers across arms."""

from __future__ import annotations

import csv
import gzip

import pytest

from unnamed.config import load_config
from unnamed.eval.generation import (
    irrelevant_sources,
    judge_agreement,
    known_citations,
    run_questions,
    score_judgments,
    summarize,
    without_answer_cases,
    write_judging_sheet,
)
from unnamed.rag.results import CaseSummary, SearchResult
from unnamed.verify.checks import reporter_keys

CFG = load_config()
REFUSAL = CFG.train.generator.refusal
PATTERN = CFG.verify.citation_markers.pattern
QUESTIONS = [
    {"id": "q1", "question": "Answerable?", "relevant_case_ids": ["1"]},
    {"id": "q2", "question": "Unanswerable?", "relevant_case_ids": []},
]


def _source():
    return SearchResult(
        rank=1, score=1.0, passage_id="100_3", text="Hearsay is excluded.",
        char_start=None, char_end=None,
        case=CaseSummary(
            case_id="1", case_name="A v. B", reporter_cite="9 U.S. 1",
            court=None, decision_date=None,
        ),
    )


class Scripted:
    """Answers well with sources, and from memory with fake and real citations without."""

    def generate(self, prompt):
        if "Sources:" not in prompt:
            return "See Fake v. Case, 111 F.3d 222, and Real v. Case, 376 U.S. 254."
        if "Unanswerable?" in prompt:
            return REFUSAL
        return "Hearsay is excluded [100_3], see 999 F.3d 1 and “Never allowed.”"


def _run(arms):
    return run_questions(
        QUESTIONS, arms, Scripted(), lambda _q: [_source()], reporter_keys(["376 U.S. 254"]),
        refusal=REFUSAL, marker_pattern=PATTERN,
    )


def _item(items, question_id, arm):
    return next(i for i in items if i["question_id"] == question_id and i["arm"] == arm)


def test_arms_differ_only_in_retrieval_and_checks():
    items = _run(["alone", "rag", "full"])
    assert len(items) == 6
    assert _item(items, "q1", "alone")["sources"] == []
    assert _item(items, "q1", "rag")["status"] == "answered"
    assert _item(items, "q1", "full")["status"] == "blocked"
    assert _item(items, "q1", "full")["answer"] is None


def test_rejected_answer_is_still_counted():
    full = _item(_run(["full"]), "q1", "full")
    assert full["raw_answer"].startswith("Hearsay")
    assert full["unsupported_citations"] == 1
    assert full["unsupported_quotes"] == 1


def test_citations_are_looked_up_so_real_ones_are_not_called_fake():
    alone = _item(_run(["alone"]), "q1", "alone")
    assert alone["reporters_flagged"] == 2
    assert alone["reporters_not_in_dataset"] == 1


def test_summary_separates_written_from_shown():
    summary = summarize(_run(["alone", "rag", "full"]))
    assert summary["full"]["unsupported_citation_rate_written"] > 0
    assert summary["full"]["unsupported_citation_rate_shown"] is None
    assert summary["rag"]["unsupported_citation_rate_shown"] > 0
    assert summary["alone"]["flagged_reporters_not_in_dataset"] == 0.5


def test_summary_measures_refusals_on_each_kind_of_question():
    summary = summarize(_run(["alone", "full"]))
    assert summary["full"]["declined_when_unanswerable"] == 1.0
    assert summary["full"]["answered_when_answerable"] == 0.0
    assert summary["alone"]["declined_when_unanswerable"] == 0.0
    assert summary["full"]["relevant_case_retrieved"] == 1.0
    assert summary["alone"]["relevant_case_retrieved"] is None


def test_known_citations_come_from_both_sides(tmp_path):
    rows = tmp_path / "rows.csv.gz"
    with gzip.open(rows, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, ["source_cite", "dest_cite"])
        writer.writeheader()
        writer.writerow(
            {"source_cite": "A v. B, 1 U.S. 2 (1800)", "dest_cite": "C, 3 F.3d 4 (1999)"}
        )
    assert known_citations(rows) == reporter_keys(["1 U.S. 2", "3 F.3d 4"])


@pytest.fixture
def sheet(tmp_path):
    items = _run(["alone", "rag", "full"])
    for item in items:
        item["run_label"] = f"untrained/{item['arm']}"
    sheet_path = tmp_path / "sheet.csv"
    key = tmp_path / "sheet.key.json"
    count = write_judging_sheet(items, sheet_path, key, 42)
    return sheet_path, key, count


def _rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _save(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_sheet_hides_the_arm_and_skips_what_was_not_shown(sheet):
    path, _, count = sheet
    # alone answers both, rag answers one and refuses one, full blocks one and refuses one.
    assert count == 3
    text = path.read_text()
    for arm in ("untrained", "alone", "full"):
        assert arm not in text


def test_judgments_become_wrong_claim_rates_per_arm(sheet):
    path, key, _ = sheet
    rows = _rows(path)
    for row, judgment in zip(rows, ["wrong", "partial", "correct"], strict=True):
        row["judgment"] = judgment
    _save(path, rows)
    scores = score_judgments(path, key)
    assert sum(score["judged"] for score in scores.values()) == 3
    wrong = sum(score["wrong"] + score["partial"] for score in scores.values())
    assert wrong == 2
    assert all(0 <= score["wrong_claim_rate"] <= 1 for score in scores.values())


def test_scores_count_note_tags_and_keep_each_question(sheet):
    path, key, _ = sheet
    rows = _rows(path)
    notes = ["Outdated: overruled in 2024", "hedged; also outdated", ""]
    for row, note in zip(rows, notes, strict=True):
        row["judgment"] = "correct"
        row["note"] = note
    _save(path, rows)
    scores = score_judgments(path, key)
    assert sum(score["notes"]["outdated"] for score in scores.values()) == 2
    assert sum(score["notes"]["hedged"] for score in scores.values()) == 1
    assert sum(score["notes"]["refusal"] for score in scores.values()) == 0
    judged = [j for score in scores.values() for j in score["by_question"].values()]
    assert judged == ["correct"] * 3


def test_blank_judgment_stops_scoring(sheet):
    path, key, _ = sheet
    with pytest.raises(ValueError, match="judgment must be"):
        score_judgments(path, key)


def _case_result(case_id):
    return SearchResult(
        rank=1, score=1.0, passage_id=f"{case_id}_0", text="Text.",
        char_start=None, char_end=None,
        case=CaseSummary(
            case_id=case_id, case_name=None, reporter_cite=None, court=None,
            decision_date=None,
        ),
    )


def test_irrelevant_sources_never_share_a_case_with_the_question():
    questions = [
        {"question": f"Q{i}?", "relevant_case_ids": [f"r{i}"]} for i in range(8)
    ]
    # Questions 0 and 1 share a case in their own results, so neither may donate to the other.
    own = {f"Q{i}?": [_case_result(f"c{i}"), _case_result(f"r{i}")] for i in range(8)}
    own["Q1?"].append(_case_result("c0"))
    retrieve = irrelevant_sources(questions, lambda q: own[q], seed=42)
    for i, question in enumerate(questions):
        given = {r.case.case_id for r in retrieve(question["question"])}
        assert f"r{i}" not in given and f"c{i}" not in given
    assert "c1" not in {r.case.case_id for r in retrieve("Q0?")}


def test_irrelevant_sources_are_deterministic():
    questions = [{"question": f"Q{i}?", "relevant_case_ids": []} for i in range(5)]
    own = {f"Q{i}?": [_case_result(f"c{i}")] for i in range(5)}
    first = irrelevant_sources(questions, lambda q: own[q], seed=1)
    second = irrelevant_sources(questions, lambda q: own[q], seed=1)
    assert [first(q["question"])[0].case.case_id for q in questions] == [
        second(q["question"])[0].case.case_id for q in questions
    ]


def test_near_miss_drops_answer_cases_and_refills():
    questions = [{"question": "Q?", "relevant_case_ids": ["gold"]}]
    ranked = [_case_result(c) for c in ("a", "gold", "b", "gold", "c", "d")]
    retrieve = without_answer_cases(questions, lambda q, k: ranked[:k], top_k=3, depth=6)
    given = retrieve("Q?")
    assert [r.case.case_id for r in given] == ["a", "b", "c"]
    assert [r.rank for r in given] == [1, 2, 3]


def test_near_miss_needs_answer_cases_and_enough_results():
    with pytest.raises(ValueError, match="no answer cases"):
        without_answer_cases([{"question": "Q?", "relevant_case_ids": []}],
                             lambda q, k: [], top_k=1, depth=5)
    with pytest.raises(ValueError, match="raise the depth"):
        without_answer_cases([{"question": "Q?", "relevant_case_ids": ["gold"]}],
                             lambda q, k: [_case_result("gold")], top_k=1, depth=5)


def test_scores_carry_intervals(sheet):
    path, key, _ = sheet
    rows = _rows(path)
    for row in rows:
        row["judgment"] = "correct"
    _save(path, rows)
    for score in score_judgments(path, key).values():
        low, high = score["wrong_claim_rate_ci"]
        assert low == 0.0 < high < 1


def test_agreement_compares_only_rows_both_judged(sheet, tmp_path):
    path, _, _ = sheet
    first, second = _rows(path), _rows(path)
    for row, judgment in zip(first, ["correct", "wrong", "partial"], strict=True):
        row["judgment"] = judgment
    for row, judgment in zip(second, ["correct", "partial", ""], strict=True):
        row["judgment"] = judgment
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _save(a, first)
    _save(b, second)
    result = judge_agreement(a, b)
    assert result["items"] == 2
    assert result["agreement"] == 0.5
    # Both call the second answer wrong in the scored sense, so that decision agrees.
    assert result["kappa_wrong_claim"] == 1.0
    assert [d["item"] for d in result["disagreements"]] == [first[1]["item"]]
