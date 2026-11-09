"""Citation and quote checks, tested against invented sources."""

from __future__ import annotations

import pytest

from unnamed.config import load_config
from unnamed.rag.results import CaseSummary, SearchResult
from unnamed.verify.checks import check_answer, prose_word_count

PATTERN = load_config().verify.citation_markers.pattern
PASSAGE = (
    "A statement is not hearsay if it is offered against a party. See Tome v. United States, "
    "513 U.S. 150, 156 (1995). The court must find “substantial evidence” of it."
)


def _results():
    case = CaseSummary(
        case_id="1",
        case_name="Bourjaily v. United States",
        reporter_cite="483 U.S. 171",
        court="Supreme Court of the United States",
        decision_date="1987-06-23",
    )
    return [
        SearchResult(
            rank=1, score=1.0, passage_id="100_3", text=PASSAGE,
            char_start=None, char_end=None, case=case,
        )
    ]


def _kinds(answer):
    return [problem.kind for problem in check_answer(answer, _results(), PATTERN).problems]


@pytest.mark.parametrize(
    "answer",
    [
        "It is not hearsay when offered against a party [100_3].",
        "The Court held so in Bourjaily v. United States, 483 U.S. 171 [100_3].",
        "Bourjaily v. United States, 483 U. S. 171, 175 (1987), says so [100_3].",
        "The passage relies on Tome v. United States, 513 U.S. 150 [100_3].",
        "“A statement is not hearsay if it is offered against a party.” [100_3]",
        'It says "not hearsay" here [100_3].',
        "“[a] statement is not hearsay ... offered against a party” [100_3]",
        "“A STATEMENT IS NOT HEARSAY” [100_3]",
        "“substantial\nevidence” [100_3]",
        "Bourjaily, 483 U.S. at 175, says so [100_3].",
        "Tome, 513 U. S. at 156, says so [100_3].",
        "Bourjaily v United States says so [100_3].",
        "Bourjaily vs. United States says so [100_3].",
    ],
)
def test_supported_answers_pass(answer):
    assert _kinds(answer) == []


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ("It is not hearsay when offered against a party.", "no_citation"),
        ("It is not hearsay [999_1].", "no_citation"),
        ("It is not hearsay [100_3] and also [999_1].", "marker"),
        ("See Smith v. Jones, 123 F.3d 456 [100_3].", "reporter"),
        ("See 999 U.S. 1 [100_3].", "reporter"),
        ("See 483 U.S. 172 [100_3].", "reporter"),
        ("See 184 F.R.D. 311 [100_3].", "reporter"),
        ("See 173 U.S. App. D.C. 187 [100_3].", "reporter"),
        ("See 999 N.E.2d 12 [100_3].", "reporter"),
        ("See 42 U.S.C. § 99999 [100_3].", "reporter"),
        ("See [1] for this [100_3].", "marker"),
        ("See Varghese v. China Southern Airlines [100_3].", "case_name"),
        ("“Hearsay is never admissible.” [100_3]", "quote"),
        ('"Hearsay is never admissible." [100_3]', "quote"),
        ("“not hearsay ... never admissible” [100_3]", "quote"),
        ("[100_3] “A statement is not hearsay and then it never ends", "quote"),
        ("See Smith, 999 U.S. at 12 [100_3].", "reporter"),
        ("See Bourjaily, 484 U.S. at 175 [100_3].", "reporter"),
        ("Miranda v Arizona says so [100_3].", "case_name"),
        ("Miranda vs. Arizona says so [100_3].", "case_name"),
        ("Under In re Gault, it is not hearsay [100_3].", "case_name"),
        ("Ex parte Young says so [100_3].", "case_name"),
    ],
)
def test_invented_sources_are_caught(answer, kind):
    assert kind in _kinds(answer)


def test_altered_word_in_a_quote_is_caught():
    assert "quote" in _kinds("“A statement is hearsay if it is offered” [100_3]")


def test_quote_pieces_must_share_one_passage():
    results = _results()
    second = results[0].model_copy(update={"passage_id": "200_1", "text": "Entirely other words."})
    answer = "“substantial evidence ... other words” [100_3]"
    report = check_answer(answer, [*results, second], PATTERN)
    assert [problem.kind for problem in report.problems] == ["quote"]


def test_fake_citation_inside_a_quote_is_caught():
    assert "reporter" in _kinds("“See 123 F.3d 456.” [100_3]")


def test_bracket_edits_are_not_mistaken_for_citations():
    assert _kinds("“[A] statement is not hearsay” [100_3]") == []


def test_report_counts_citations_and_quotes():
    answer = "“not hearsay” [100_3], see 483 U.S. 171 and Bourjaily v. United States."
    report = check_answer(answer, _results(), PATTERN)
    assert report.passed
    assert report.quotes == 1
    assert report.citations == 3


def test_nothing_retrieved_means_nothing_passes():
    assert not check_answer("Anything [100_3].", [], PATTERN).passed


def test_court_edits_in_brackets_are_not_citations():
    assert _kinds("The interests of the [employee] matter here [100_3].") == []


def test_unclosed_quote_cannot_swallow_a_real_marker():
    assert _kinds("“A statement is not hearsay [100_3]") == []


def test_invented_words_inside_brackets_are_caught():
    assert "quote" in _kinds("“not [fully invented] hearsay” [100_3]")


def test_case_name_with_quotation_marks_is_allowed():
    results = _results()
    results[0].case.case_name = "Alexander v. “Americans United” Inc."
    report = check_answer("See Alexander v. “Americans United” Inc. [100_3].", results, PATTERN)
    assert report.passed


def test_marker_lists_check_every_source():
    assert _kinds("It holds [100_3, 100_3].") == []
    assert "marker" in _kinds("It holds [100_3, 999_1].")
    assert "no_citation" in _kinds("It holds [998_1; 999_1].")


def test_markdown_italics_do_not_hide_a_real_case_name():
    assert _kinds("See _Bourjaily v. United States_ [100_3].") == []


def test_prose_word_count_ignores_citations():
    citations_only = (
        "Miranda v. Arizona, 384 U.S. 436, 440 (1966) [12046400_155]; "
        "Rhode Island v. Innis, 446 U.S. 291, 295 (1980) [6182222_45]."
    )
    assert prose_word_count(citations_only) == 0
    assert prose_word_count("Police must warn suspects before questioning [1_2].") == 5
