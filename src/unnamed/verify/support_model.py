"""A trained check: does each sentence say what the passage it cites says?

The rule-based checks confirm that a cited passage was retrieved. They can't tell that
the passage doesn't state the claim, which is how a fluent answer with real source ids
ends up wrong. This module turns an answer into a few numbers per sentence and lets a
small classifier decide.

Per sentence, against the passages it cites:

- ``lexical``: share of its content words that are in the passages;
- ``bigram``: share of its content-word pairs that are in the passages, in order;
- ``cosine``: similarity of the sentence and the passages, as the retriever embeds them;
- ``best_sentence``: its similarity to the closest single sentence of the passages.

An answer is as weak as its weakest sentence, so its features are the lowest and the
mean of each, plus how many claim sentences it has and how many cite nothing themselves.

A sentence can restate its passage faithfully and still answer a different question, so
four more features compare the question with what was cited and what was said: its
similarity to the closest cited passage, to the cited passages on average, to the whole
answer, and to the answer's least related sentence.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from unnamed.verify.support import claims, content_words, overlap, split_sentences

SENTENCE_FEATURES = ("lexical", "bigram", "cosine", "best_sentence")
ANSWER_FEATURES = (
    *(f"lowest_{name}" for name in SENTENCE_FEATURES),
    *(f"mean_{name}" for name in SENTENCE_FEATURES),
    "claim_sentences",
    "uncited_share",
    "question_best_passage",
    "question_mean_passage",
    "question_answer",
    "question_weakest_sentence",
)

Encoder = Callable[[list[str]], np.ndarray]


def bigram_overlap(sentence: str, passage_text: str) -> float:
    words = content_words(sentence)
    pairs = list(zip(words, words[1:], strict=False))
    if not pairs:
        return 0.0
    passage_words = content_words(passage_text)
    pool = set(zip(passage_words, passage_words[1:], strict=False))
    return sum(pair in pool for pair in pairs) / len(pairs)


class Embeddings:
    """Encode each text once. Vectors are unit length, so a dot product is a cosine."""

    def __init__(self, encode: Encoder) -> None:
        self._encode = encode
        self._vectors: dict[str, np.ndarray] = {}

    def add(self, texts: list[str]) -> None:
        new = sorted({text for text in texts if text not in self._vectors})
        if new:
            for text, vector in zip(new, self._encode(new), strict=True):
                self._vectors[text] = vector

    def __getitem__(self, text: str) -> np.ndarray:
        if text not in self._vectors:
            self.add([text])
        return self._vectors[text]


def pair_features(sentence: str, passage_texts: list[str], embeddings: Embeddings) -> list[float]:
    """The four numbers for one sentence and the passages it cites."""
    joined = " ".join(passage_texts)
    if not joined.strip():
        return [0.0, 0.0, 0.0, 0.0]
    pieces = [piece for text in passage_texts for piece in split_sentences(text) if piece.strip()]
    embeddings.add([sentence, joined, *pieces])
    vector = embeddings[sentence]
    return [
        overlap(sentence, joined),
        bigram_overlap(sentence, joined),
        float(vector @ embeddings[joined]),
        max(float(vector @ embeddings[piece]) for piece in pieces),
    ]


def answer_features(
    question: str,
    answer: str,
    passages: dict[str, str],
    marker_pattern: str,
    embeddings: Embeddings,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-sentence features and the answer's own, or None if it makes no checkable claim."""
    found = claims(answer, passages, marker_pattern)
    if not found:
        return None
    rows = np.array(
        [
            pair_features(sentence, [passages[source] for source in cited], embeddings)
            for sentence, cited in found
        ]
    )
    with_own_id = sum(bool(re.search(marker_pattern, piece)) for piece in split_sentences(answer))
    uncited = 1 - min(1.0, with_own_id / len(found))
    cited_texts = sorted({passages[source] for _, cited in found for source in cited})
    sentences = [sentence for sentence, _ in found]
    whole = " ".join(sentences)
    embeddings.add([question, whole, *cited_texts, *sentences])
    asked = embeddings[question]
    to_passages = [float(asked @ embeddings[text]) for text in cited_texts] or [0.0]
    relevance = [
        max(to_passages),
        float(np.mean(to_passages)),
        float(asked @ embeddings[whole]),
        min(float(asked @ embeddings[sentence]) for sentence in sentences),
    ]
    summary = np.concatenate(
        [rows.min(axis=0), rows.mean(axis=0), [len(found), uncited], relevance]
    )
    return rows, summary


class SupportCheck:
    """A saved classifier and the encoder it was trained with, ready to score an answer.

    ``score`` is the probability that the answer is fully supported, from 0 to 1, or
    None when the answer makes no claim a sentence at a time (a bare refusal, say).
    """

    def __init__(self, model: Any, encode: Encoder, marker_pattern: str) -> None:
        self._model = model
        self._embeddings = Embeddings(encode)
        self._pattern = marker_pattern

    @classmethod
    def load(cls, path: Path, encode: Encoder, marker_pattern: str) -> SupportCheck:
        import joblib

        return cls(joblib.load(path), encode, marker_pattern)

    def score(self, question: str, answer: str, passages: dict[str, str]) -> float | None:
        features = answer_features(question, answer, passages, self._pattern, self._embeddings)
        if features is None:
            return None
        return float(self._model.predict_proba(features[1].reshape(1, -1))[0, 1])


def build_support_check(
    model_path: Path, encoder_name: str, marker_pattern: str
) -> Callable[[str, str, list[Any]], bool] | None:
    """The trained check as a yes-or-no on an answer, or None if it hasn't been trained.

    The cut-off is saved beside the model by ``scripts/support_check.py``. An answer
    with no claim to score has nothing for this check to object to.
    """
    import json

    settings = model_path.with_suffix(".json")
    if not model_path.exists() or not settings.exists():
        return None
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(encoder_name)
    check = SupportCheck.load(
        model_path,
        lambda texts: encoder.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        ),
        marker_pattern,
    )
    threshold = json.loads(settings.read_text(encoding="utf-8"))["threshold"]

    def supported(question: str, answer: str, sources: list[Any]) -> bool:
        passages = {source.passage_id: source.text for source in sources}
        score = check.score(question, answer, passages)
        return score is None or score >= threshold

    return supported
