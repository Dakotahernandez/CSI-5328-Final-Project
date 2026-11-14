"""The trained support check: features from an answer, and the yes-or-no it gives."""

from __future__ import annotations

import numpy as np

from unnamed.config import load_config
from unnamed.verify.support_model import (
    ANSWER_FEATURES,
    Embeddings,
    SupportCheck,
    answer_features,
    bigram_overlap,
    pair_features,
)

PATTERN = load_config().verify.citation_markers.pattern
PASSAGE = "Hearsay is an out of court statement offered to prove the truth of the matter asserted."
QUESTION = "What is hearsay?"
WORDS = ["hearsay", "statement", "court", "truth", "matter", "lease", "contract", "land"]


def encode(texts):
    """A stand-in for the retriever: one dimension per known word, unit length."""
    rows = np.array([[float(word in text.lower()) for word in WORDS] for text in texts])
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norms == 0, 1.0, norms)


def test_each_text_is_encoded_once():
    calls = []

    def counting(texts):
        calls.extend(texts)
        return encode(texts)

    embeddings = Embeddings(counting)
    embeddings.add(["hearsay", "lease"])
    embeddings.add(["hearsay", "land"])
    assert sorted(calls) == ["hearsay", "land", "lease"]
    assert np.allclose(embeddings["hearsay"], encode(["hearsay"])[0])


def test_word_pairs_must_be_in_order():
    assert bigram_overlap("statement offered to prove truth", PASSAGE) == 1.0
    assert bigram_overlap("truth prove offered statement", PASSAGE) == 0.0


def test_a_restated_sentence_scores_higher_than_one_about_something_else():
    embeddings = Embeddings(encode)
    restated = pair_features(
        "Hearsay is an out of court statement offered to prove the truth.", [PASSAGE], embeddings
    )
    other = pair_features(
        "A lease is a contract that conveys land for a term.", [PASSAGE], embeddings
    )
    assert all(a > b for a, b in zip(restated, other, strict=True))
    assert pair_features("Anything at all here.", [""], embeddings) == [0.0] * 4


def test_answer_features_line_up_with_their_names():
    answer = (
        "Hearsay is an out of court statement offered to prove the truth [10_1]. "
        "A lease is a contract that conveys land for a term [10_1]."
    )
    rows, summary = answer_features(
        QUESTION, answer, {"10_1": PASSAGE}, PATTERN, Embeddings(encode)
    )
    named = dict(zip(ANSWER_FEATURES, summary, strict=True))
    assert rows.shape == (2, 4)
    assert named["claim_sentences"] == 2
    assert named["uncited_share"] == 0
    # The weakest sentence is the one about leases; the mean sits above it.
    assert named["lowest_lexical"] < named["mean_lexical"]
    assert named["question_best_passage"] > 0.4
    assert named["question_weakest_sentence"] == 0


def test_an_answer_with_no_claim_has_no_features():
    assert answer_features(QUESTION, "No.", {"10_1": PASSAGE}, PATTERN, Embeddings(encode)) is None


class Model:
    """Scores an answer by its weakest sentence's word overlap."""

    def predict_proba(self, rows):
        lowest = rows[:, ANSWER_FEATURES.index("lowest_lexical")]
        return np.column_stack([1 - lowest, lowest])


def test_check_scores_an_answer_between_zero_and_one():
    check = SupportCheck(Model(), encode, PATTERN)
    grounded = "Hearsay is an out of court statement offered to prove the truth [10_1]."
    made_up = "A lease is a contract that conveys land for a term of years [10_1]."
    assert check.score(QUESTION, grounded, {"10_1": PASSAGE}) == 1.0
    assert check.score(QUESTION, made_up, {"10_1": PASSAGE}) == 0.0
    assert check.score(QUESTION, "No.", {"10_1": PASSAGE}) is None
