"""How much of an answer is in the passages it cites.

The source checks confirm that a cited passage was retrieved, not that it says what
the answer claims. This measure looks at the wording: for each sentence, the share of
its content words that also appear in the passages that sentence cites. It is crude,
since a paraphrase scores low and a sentence that reuses a passage's words to say
something else scores high, but it needs no judge, and it separates answers that
restate their sources from answers written from memory with a source id attached.
"""

from __future__ import annotations

import re
from statistics import mean

from pydantic import BaseModel

from unnamed.rag.results import SearchResult
from unnamed.verify.checks import (
    _CASE_NAME,
    _ONE_PARTY,
    _REPORTER,
    _SHORT_FORM,
    expand_marker_lists,
)

_SENTENCE_BREAK = re.compile(r"(?<=[.!?”\"])\s+(?=[A-Z“\"\[])")
_NOT_A_SENTENCE_END = re.compile(
    r"(?:\bv|\b[A-Z]|Inc|Co|Corp|Ltd|No|Nos|Id|id|Cir|Cf|cf|St|Mr|Ms|Dr|Jr|Sr|Supp|App|Ct|Ed|"
    r"Stat|Rev|Sec|Art|Fed|Civ|Crim|Evid|al|e\.g|i\.e)\.$"
)
# Words that say nothing about what a sentence claims.
_STOPWORDS = frozenset(
    "the a an and or of to in on for with by at from as is are was were be been being that "
    "this these those it its which who whom whose not no nor but if then than so such into "
    "over under after before may must shall can could would should will also any all each "
    "other more most some only own same very when where while about against between through "
    "during above below up down out off again further once here there why how both few what "
    "have has had do does did their they them he she his her we our you your me my".split()
)
# A sentence with fewer content words than this is a heading or a bare citation.
MIN_CONTENT_WORDS = 4


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for piece in _SENTENCE_BREAK.split(text):
        if sentences and _NOT_A_SENTENCE_END.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def content_words(text: str) -> list[str]:
    """Lowercase words of three letters or more, without citations or stopwords."""
    for pattern in (_REPORTER, _SHORT_FORM, _CASE_NAME, _ONE_PARTY):
        text = pattern.sub(" ", text)
    text = re.sub(r"\([^()]*\)", " ", text)
    return [word for word in re.findall(r"[a-z]{3,}", text.lower()) if word not in _STOPWORDS]


class Support(BaseModel):
    # One score per sentence that makes a claim, in order.
    sentences: list[float]

    @property
    def mean(self) -> float | None:
        return mean(self.sentences) if self.sentences else None

    @property
    def lowest(self) -> float | None:
        return min(self.sentences, default=None)


def claims(
    answer: str, passages: dict[str, str], marker_pattern: str
) -> list[tuple[str, list[str]]]:
    """Each sentence that makes a claim, without its source ids, and the ids it rests on.

    A sentence with no source id of its own rests on every passage the answer cites,
    since an answer often states a rule and cites it in the next sentence.
    """
    answer = expand_marker_lists(answer)
    cited_anywhere = set(re.findall(marker_pattern, answer)) & passages.keys()
    found: list[tuple[str, list[str]]] = []
    for sentence in split_sentences(answer):
        cited = set(re.findall(marker_pattern, sentence)) & passages.keys() or cited_anywhere
        text = re.sub(marker_pattern, " ", sentence)
        if len(content_words(text)) >= MIN_CONTENT_WORDS:
            found.append((" ".join(text.split()), sorted(cited)))
    return found


def overlap(sentence: str, passage_text: str) -> float:
    """Share of the sentence's content words that are in the passage text."""
    words = content_words(sentence)
    pool = set(content_words(passage_text))
    return sum(word in pool for word in words) / len(words) if words else 0.0


def answer_support(answer: str, passages: dict[str, str], marker_pattern: str) -> Support:
    """Score each claim sentence against the passages it cites, by passage id."""
    return Support(
        sentences=[
            overlap(sentence, " ".join(passages[source] for source in cited))
            for sentence, cited in claims(answer, passages, marker_pattern)
        ]
    )


def passages_by_id(sources: list[SearchResult]) -> dict[str, str]:
    return {source.passage_id: source.text for source in sources}
