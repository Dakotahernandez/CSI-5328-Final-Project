"""Check an answer against the passages it was written from.

An answer passes only if it cites at least one retrieved passage, and every
citation and quote it contains can be found in the retrieved text. The whole
opinion does not count: Gemma never sees it, so a quote from elsewhere in the
case could not have come from what the model was given. The checks are
deliberately strict, so a real source written unusually can fail, but an
invented one should not pass.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel

from unnamed.rag.results import SearchResult

# "unsupported" comes from the trained support check (verify/support_model.py), which
# runs after these rule-based checks when it is turned on. "overruled" comes from
# verify/overruled.py, when the database has a table of overruled decisions.
ProblemKind = Literal[
    "no_citation", "marker", "reporter", "case_name", "quote", "unsupported", "overruled"
]

# Not checked, and so able to pass when invented: "Id." (it points at the previous
# citation), and a case named by one party alone ("Under Roe, ..."), which can't be told
# apart from ordinary capitalized words.

# An unclosed quote runs to the end of the answer, so it is checked rather than skipped.
_CURLY_QUOTE = re.compile(r"“([^”]*)(?:”|$)")
_STRAIGHT_QUOTE = re.compile(r'"([^"]*)(?:"|$)')
# Where a quote was edited or cut: "... [t]he ...", "...", "…". Each piece is checked alone.
_QUOTE_BREAK = re.compile(r"\S*\[[^\]\s]*\]\S*|\.\s*\.\s*\.(?:\s*\.)?|…")
_WORD = re.compile(r"\w+")
# Volume, reporter or code, page: "483 U.S. 171", "99 F.3d 1372", "42 U.S.C. § 1983".
_REPORTER_NAME = r"([A-Z][A-Za-z'’]*\.(?:\s?(?:[A-Z][A-Za-z'’]*\.?|\d[a-z]{1,2}\.?))*)"
_REPORTER = re.compile(r"\b(\d{1,4})\s+" + _REPORTER_NAME + r"\s+(?:§+\s*)?(\d{1,5})\b")
# A short form gives a pin page, not the first page: "384 U.S. at 444". Only its volume
# and reporter can be checked, against the full citations in the sources.
_SHORT_FORM = re.compile(r"\b(\d{1,4})\s+" + _REPORTER_NAME + r"\s+at\s+\d{1,5}\b")
# "v." is usual, but "v", "vs." and "vs" name a case too.
_CASE_NAME = re.compile(r"([A-Z][\w'’&.-]*)\s+vs?\.?\s+([A-Z][\w'’&-]*)")
# Cases with one party: "In re Gault", "Ex parte Young".
_ONE_PARTY = re.compile(r"\b(In re|Ex parte)\s+([A-Z][\w'’&-]*)")
# Several sources in one bracket: [123_4, 567_8]. Each gets checked on its own.
_MARKER_LIST = re.compile(r"\[\s*(\d+(?:_\d+)?(?:\s*[,;]\s*\d+(?:_\d+)?)+)\s*\]")


class CheckProblem(BaseModel):
    kind: ProblemKind
    text: str


class CheckReport(BaseModel):
    problems: list[CheckProblem]
    # Counted so fake-citation rates can be reported with and without the checks.
    citations: int
    quotes: int

    @property
    def passed(self) -> bool:
        return not self.problems


def _words(text: str) -> str:
    """Lowercased words between spaces, so matches fall on whole words."""
    return f" {' '.join(_WORD.findall(text.lower()))} "


def _reporter_key(match: re.Match[str]) -> str:
    reporter = re.sub(r"[^a-z0-9]", "", match[2].lower())
    return f"{match[1]} {reporter} {match[3]}"


def reporter_keys(texts: Iterable[str]) -> set[str]:
    return {_reporter_key(match) for text in texts for match in _REPORTER.finditer(text)}


def _volume_key(match: re.Match[str]) -> str:
    """Volume and reporter only, from either a full citation or a short form: "384 us"."""
    return f"{match[1]} {re.sub(r'[^a-z0-9]', '', match[2].lower())}"


def expand_marker_lists(answer: str) -> str:
    return _MARKER_LIST.sub(
        lambda match: " ".join(f"[{part}]" for part in re.split(r"\s*[,;]\s*", match[1])), answer
    )


def prose_word_count(text: str) -> int:
    """Words left after removing citations: how much an answer actually explains.

    Only lowercase words count, so the rest of a long party name ("Rhode Island v.
    Innis") isn't mistaken for explanation. Sentence-initial words are missed too,
    which errs toward calling an answer short.
    """
    text = _MARKER_LIST.sub(" ", text)
    text = re.sub(r"\[\d+(?:_\d+)?\]", " ", text)
    text = _REPORTER.sub(" ", text)
    text = _SHORT_FORM.sub(" ", text)
    text = _CASE_NAME.sub(" ", text)
    text = _ONE_PARTY.sub(" ", text)
    text = re.sub(r"\([^()]*\)", " ", text)
    return len(re.findall(r"\b[a-z]{3,}\b", text))


def _split_quotes(answer: str) -> tuple[list[str], str]:
    """Return the quotes, and the answer with them removed."""
    quotes: list[str] = []

    def take(match: re.Match[str]) -> str:
        if match[1].strip():
            quotes.append(match[1])
        return " "

    rest = _CURLY_QUOTE.sub(take, answer)
    rest = _STRAIGHT_QUOTE.sub(take, rest)
    return quotes, rest


def _quote_found(quote: str, passages: list[str]) -> bool:
    pieces = [_words(piece) for piece in _QUOTE_BREAK.split(quote)]
    pieces = [piece for piece in pieces if piece.strip()]
    if not pieces:
        return False
    return any(all(piece in passage for piece in pieces) for passage in passages)


def _case_name_found(before: str, after: str, results: list[SearchResult], text: str) -> bool:
    if _words(f"{before} v {after}") in text or _words(f"{before} vs {after}") in text:
        return True
    # "Hartford Underwriters v. Union Planters" shortens the stored party names.
    for result in results:
        parties = re.split(r"\sv\.\s", result.case.case_name or "", maxsplit=1)
        if (
            len(parties) == 2
            and _words(before).strip() in _words(parties[0])
            and _words(after).strip() in _words(parties[1])
        ):
            return True
    return False


def check_answer(answer: str, results: list[SearchResult], marker_pattern: str) -> CheckReport:
    """Find every citation and quote in ``answer`` that the results do not support."""
    problems: list[CheckProblem] = []
    passage_ids = {result.passage_id for result in results}
    sources = [
        text
        for result in results
        for text in (result.text, result.case.case_name or "", result.case.reporter_cite or "")
    ]
    known_reporters = reporter_keys(sources)
    # A passage may itself use a short form, for a case it cited in full earlier.
    known_volumes = {
        _volume_key(match)
        for text in sources
        for regex in (_REPORTER, _SHORT_FORM)
        for match in regex.finditer(text)
    }
    source_words = _words(" ".join(sources))
    # A quote may repeat a name that has quotation marks: Alexander v. "Americans United" Inc.
    quotable = [
        _words(text)
        for result in results
        for text in (result.text, result.case.case_name or "")
    ]

    # Take real markers out first, so an unclosed quote cannot swallow one.
    real_markers: list[str] = []

    def take_real_marker(match: re.Match[str]) -> str:
        if match[1] in passage_ids:
            real_markers.append(match[1])
            return " "
        return match[0]

    answer = expand_marker_lists(answer)
    unmarked = re.sub(marker_pattern, take_real_marker, answer)
    quotes, outside_quotes = _split_quotes(unmarked)
    # Any other bracket inside a quote is an edit like "[1999]", not a citation.
    bad_markers = re.findall(marker_pattern, outside_quotes)
    prose = re.sub(marker_pattern, " ", outside_quotes)

    if not real_markers:
        problems.append(CheckProblem(kind="no_citation", text=answer[:200]))
    problems += [CheckProblem(kind="marker", text=marker) for marker in bad_markers]

    # Citations written out are checked inside quotes too: a quote can name a fake case.
    reporter_matches = list(_REPORTER.finditer(answer))
    problems += [
        CheckProblem(kind="reporter", text=match[0])
        for match in reporter_matches
        if _reporter_key(match) not in known_reporters
    ]
    short_matches = list(_SHORT_FORM.finditer(answer))
    problems += [
        CheckProblem(kind="reporter", text=match[0])
        for match in short_matches
        if _volume_key(match) not in known_volumes
    ]
    one_party = list(_ONE_PARTY.finditer(prose))
    problems += [
        CheckProblem(kind="case_name", text=match[0])
        for match in one_party
        if _words(f"{match[1]} {match[2]}") not in source_words
    ]
    name_matches = list(_CASE_NAME.finditer(prose))
    problems += [
        CheckProblem(kind="case_name", text=match[0])
        for match in name_matches
        # Markdown italics leave underscores: _Crawford v. Washington_.
        if not _case_name_found(
            match[1].strip("_"), match[2].strip("_"), results, source_words
        )
    ]
    problems += [
        CheckProblem(kind="quote", text=quote)
        for quote in quotes
        if not _quote_found(quote, quotable)
    ]
    return CheckReport(
        problems=problems,
        citations=len(real_markers) + len(bad_markers) + len(reporter_matches)
        + len(short_matches) + len(one_party) + len(name_matches),
        quotes=len(quotes),
    )
