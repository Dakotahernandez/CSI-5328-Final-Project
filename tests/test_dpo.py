"""Round 2 variant C: preference pairs from the student's own replies, and DPO's loss."""

from __future__ import annotations

import pytest

from unnamed.config import load_config
from unnamed.rag.results import CaseSummary, SearchResult
from unnamed.train.dpo import build_pairs, dpo_loss, rejection_reason
from unnamed.verify.minicheck import chunk

CFG = load_config()
PATTERN = CFG.verify.citation_markers.pattern
GEN = CFG.train.generator
PASSAGE = "Hearsay is an out of court statement offered to prove the truth of the matter asserted."
GOOD = (
    "Hearsay is an out of court statement that is offered to prove the truth of the matter "
    "asserted [100_1]. A statement of that kind, made out of court and offered for its "
    "truth, is hearsay under this passage, and the matter asserted is what it proves [100_1]."
)


def _source(passage_id, text):
    return SearchResult(
        rank=1, score=1.0, passage_id=passage_id, text=text, char_start=None, char_end=None,
        case=CaseSummary(case_id=passage_id, case_name=None, reporter_cite=None, court=None,
                         decision_date=None),
    ).model_dump()


def _example(answerable=True):
    return {
        "prompt": "P", "completion": GOOD if answerable else GEN.refusal,
        "answerable": answerable, "allowed_ids": ["100_1"],
        "sources": [_source("100_1", PASSAGE), _source("200_2", "A lease is a contract.")],
    }


@pytest.mark.parametrize(
    ("reply", "answerable", "reason"),
    [
        (GOOD, True, None),
        (GEN.refusal, True, "refused where the teacher answered"),
        (GOOD, False, "answered where the teacher refused"),
        (GEN.refusal, False, None),
        (GOOD.replace("100_1", "200_2"), True, "failed the source checks"),
    ],
)
def test_a_reply_is_rejected_only_when_a_program_shows_it_is_worse(reply, answerable, reason):
    got = rejection_reason(reply, _example(answerable), GEN, PATTERN)
    if reason == "failed the source checks":
        assert got is not None
    else:
        assert got == reason


def test_the_checker_can_reject_an_answer_the_filters_pass():
    assert rejection_reason(GOOD, _example(), GEN, PATTERN, verify=lambda r, s: False) == (
        "a claim the checker finds unsupported"
    )


def test_one_pair_per_prompt_from_the_first_bad_reply():
    pairs, reasons = build_pairs(
        [_example(), _example(answerable=False)],
        [[GOOD, GEN.refusal, "x"], [GEN.refusal]],
        GEN, PATTERN,
    )
    assert [(p["chosen"], p["rejected"]) for p in pairs] == [(GOOD, GEN.refusal)]
    assert reasons["fine"] == 2


def test_dpo_loss_falls_as_the_chosen_answer_gains():
    import torch

    zero = torch.zeros(1)
    even, _ = dpo_loss(zero, zero, zero, zero, beta=0.1)
    better, margin = dpo_loss(torch.ones(1) * 5, zero, zero, zero, beta=0.1)
    assert better < even
    assert margin.item() > 0


def test_minicheck_chunks_keep_whole_sentences():
    text = " ".join(f"Sentence number {n} has five words." for n in range(300))
    chunks = chunk(text, words=100)
    assert all(len(c.split()) <= 100 for c in chunks)
    assert " ".join(chunks).split() == text.split()
