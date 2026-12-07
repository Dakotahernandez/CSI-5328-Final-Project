"""Question to result: search, write an answer, check it, show it or refuse.

Turning off retrieval or checks gives the baselines: Gemma alone, and standard
RAG. The check always runs, so fake citations can be counted even when it isn't
allowed to block anything.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Literal

from pydantic import BaseModel, computed_field

from unnamed.rag.generate import Generator
from unnamed.rag.prompts import NO_SOURCES_PROMPT, build_prompt, build_verify_prompt
from unnamed.rag.results import SearchResult
from unnamed.verify.checks import CheckProblem, check_answer
from unnamed.verify.overruled import overruled_problems

Status = Literal["answered", "refused", "blocked"]


class AnswerResult(BaseModel):
    question: str
    # refused: the model declined, or nothing was found. blocked: the checks rejected it.
    status: Status
    # What a person may read. None when blocked: a rejected answer is never shown.
    answer: str | None
    # Kept for scoring only, and never sent to the GUI.
    raw_answer: str | None
    sources: list[SearchResult]
    problems: list[CheckProblem]
    citations: int
    quotes: int

    @computed_field
    @property
    def newest_source_year(self) -> int | None:
        """Year of the newest case among the sources, when any has a date.

        The checks confirm a source was retrieved, not that it is still good law, so
        a reader needs to know how old the newest source is.
        """
        years = [
            int(source.case.decision_date[:4])
            for source in self.sources
            if source.case.decision_date and source.case.decision_date[:4].isdigit()
        ]
        return max(years, default=None)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _is_refusal(text: str, refusal: str, marker_pattern: str) -> bool:
    """The model declined: it opens with the refusal, or says it anywhere and cites nothing.

    Gemma varies the ending: "The sources do not support a definition of hearsay." It may
    also lead in: "Based on the sources provided, the sources do not support an answer."
    Or reword the start: "The provided sources do not support an answer to whether ...",
    so the uncited case matches without the refusal's first word.
    An answer that cites a source and says one part isn't supported is still an answer.
    """
    opening = _words(refusal)[:-2]
    words = _words(text)
    if words[: len(opening)] == opening:
        return True
    core = opening[1:] if len(opening) > 2 else opening
    said = f" {' '.join(core)} " in f" {' '.join(words)} "
    return said and not re.search(marker_pattern, text)


def answer_question(
    question: str,
    generator: Generator,
    retrieve: Callable[[str], list[SearchResult]] | None,
    *,
    refusal: str,
    marker_pattern: str,
    use_checks: bool = True,
    supported: Callable[[str, str, list[SearchResult]], bool] | None = None,
    overruled: Mapping[str, str] | None = None,
    prompt_style: str = "default",
    verify: bool = False,
) -> AnswerResult:
    """``retrieve=None`` is the baseline that answers with no sources.

    ``supported`` is the trained support check, if one is set up: given the question,
    the answer and its sources, it says whether the answer may be shown. It only runs
    on an answer that passed the rule-based checks.

    ``overruled`` maps an overruled case's id to the reason to show (see
    verify/overruled.py). Citing a passage from one of those cases blocks the answer.
    Empty or None, as for a database without the table, turns the check off.
    """

    def result(status: Status, answer: str | None, raw: str | None, sources, report=None):
        return AnswerResult(
            question=question,
            status=status,
            answer=answer,
            raw_answer=raw,
            sources=sources,
            problems=report.problems if report else [],
            citations=report.citations if report else 0,
            quotes=report.quotes if report else 0,
        )

    sources = retrieve(question) if retrieve else []
    if retrieve is None:
        prompt = NO_SOURCES_PROMPT.format(question=question)
    elif sources:
        prompt = build_prompt(question, sources, refusal, prompt_style)
    else:
        return result("refused", refusal, None, [])

    raw = generator.generate(prompt)
    if retrieve is not None and _is_refusal(raw, refusal, marker_pattern):
        return result("refused", refusal, raw, sources)
    if verify and retrieve is not None:
        ids = set(re.findall(r"\d+(?:_\d+)?", raw))
        cited = [s for s in sources if s.passage_id in ids] or sources
        raw = generator.generate(build_verify_prompt(question, raw, cited, refusal))
        if _is_refusal(raw, refusal, marker_pattern):
            return result("refused", refusal, raw, sources)
    report = check_answer(raw, sources, marker_pattern)
    # Recorded in every arm, like the other problems, so it can be counted; it blocks
    # only where the checks are on.
    report.problems += overruled_problems(raw, sources, marker_pattern, overruled or {})
    if use_checks and not report.passed:
        return result("blocked", None, raw, sources, report)
    if use_checks and supported is not None and not supported(question, raw, sources):
        report.problems.append(CheckProblem(kind="unsupported", text=""))
        return result("blocked", None, raw, sources, report)
    return result("answered", raw, raw, sources, report)
