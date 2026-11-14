"""The v4 training set: base Gemma's answers, kept only when a program can vouch for them."""

from __future__ import annotations

import json

import pytest

from unnamed.config import load_config
from unnamed.rag.results import CaseSummary, SearchResult
from unnamed.train.distill import build_prompts, distill, judge_reply
from unnamed.verify.support import answer_support, content_words

CFG = load_config()
PATTERN = CFG.verify.citation_markers.pattern
GEN = CFG.train.generator
PASSAGE = (
    "Hearsay is an out of court statement offered to prove the truth of the matter asserted."
)
GROUNDED = (
    "Hearsay is an out of court statement that is offered to prove the truth of the matter "
    "asserted [100_1]. A statement of that kind, made out of court and offered for its "
    "truth, is hearsay under this passage, and the matter asserted is what it proves [100_1]."
)


def _source(passage_id, text):
    return SearchResult(
        rank=1, score=1.0, passage_id=passage_id, text=text, char_start=None, char_end=None,
        case=CaseSummary(case_id=passage_id, case_name=None, reporter_cite=None, court=None,
                         decision_date=None),
    )


def _example(oracle=("100_1",)):
    sources = [_source("100_1", PASSAGE), _source("200_2", "A lease is a contract for land.")]
    return {"index": 0, "prompt": "P", "oracle_ids": list(oracle),
            "sources": [source.model_dump() for source in sources]}


def test_support_is_the_share_of_a_sentences_words_in_what_it_cites():
    passages = {"100_1": PASSAGE}
    restated = answer_support(
        "Hearsay is an out of court statement offered to prove the truth [100_1].",
        passages, PATTERN,
    )
    assert restated.sentences == [1.0]
    from_memory = answer_support(
        "Courts exclude unreliable testimony because juries overvalue it [100_1].",
        passages, PATTERN,
    )
    assert from_memory.lowest == 0.0


def test_a_sentence_with_no_id_is_scored_against_everything_the_answer_cites():
    answer = (
        "Hearsay is an out of court statement offered for truth. "
        "It is offered to prove the truth of the matter asserted [100_1]."
    )
    assert answer_support(answer, {"100_1": PASSAGE}, PATTERN).sentences == [1.0, 1.0]


def test_citations_and_stopwords_are_not_content():
    words = content_words("See Smith v. Jones, 384 U.S. 436 (1966), which the court must apply.")
    assert words == ["see", "court", "apply"]


def test_a_grounded_answer_is_kept():
    assert judge_reply(GROUNDED, _example(), GEN, PATTERN) == "answer"


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        ("The sources do not support an answer.", "refusal"),
        (GROUNDED + " A statement of that kind is also", "cut off"),
        (GROUNDED.replace("[100_1].", "[200_2].", 1), "cited a distractor"),
        (GROUNDED + " See Smith v. Jones, 384 U.S. 436.", "failed the source checks"),
        (GROUNDED + " The sources do not mention the exceptions [100_1].", "hedged"),
        (GROUNDED + " Courts exclude unreliable testimony because juries overvalue it "
         "[100_1].", "a sentence its sources don't support"),
        ("Hearsay is an out of court statement offered to prove the truth [100_1].",
         "too short"),
    ],
)
def test_other_replies_are_refusals_or_dropped(reply, why):
    assert judge_reply(reply, _example(), GEN, PATTERN) == why


ROWS = [
    {
        "question": f"What is rule {n}?",
        "gold_text": f"Rule {n} applies. Smith v. Jones, {n} U.S. 1.",
        "citations": [[f"{n} U.S. 1", "x"]],
        "short_citations": [f"{n} U.S. 1\n\n{PASSAGE} Rule {n}."],
    }
    for n in range(100, 140)
]


def test_prompts_are_the_same_on_every_run():
    first = build_prompts(ROWS, GEN, seed=42)
    assert first == build_prompts(ROWS, GEN, seed=42)
    with_passages = [example for example in first if example["oracle_ids"]]
    assert 20 < len(with_passages) < 40  # about 80% show the real excerpt
    assert all(len(example["sources"]) == GEN.sources for example in first)


def test_distill_keeps_grounded_answers_and_the_refusal_mix(tmp_path):
    calls = []

    def generate(prompts):
        calls.append(len(prompts))
        replies = []
        for prompt in prompts:
            source_id = next(
                e["oracle_ids"][0] for e in build_prompts(ROWS, GEN, 42) if e["prompt"] == prompt
            )
            number = int(prompt.split("What is rule ")[1][:3])
            # Every fourth prompt is refused; the rest restate the passage.
            replies.append(
                "The sources do not support an answer." if number % 4 == 0
                else GROUNDED.replace("100_1", source_id)
            )
        return replies

    out, cache = tmp_path / "train-distilled.jsonl", tmp_path / "replies.jsonl"
    summary = distill(ROWS, out, cache, generate, GEN, PATTERN, 42, batch_size=8)
    examples = [json.loads(line) for line in out.read_text().splitlines()]
    assert summary["answers"] == sum(e["answerable"] for e in examples) > 0
    refusals = [e for e in examples if not e["answerable"]]
    assert all(e["completion"] == GEN.refusal for e in refusals)
    assert len(refusals) == round(summary["answers"] * 0.25)
    assert summary["refusals_passages_fell_short"] == len(refusals) // 2

    # A second run answers nothing again: every reply is already saved.
    before = sum(calls)
    assert distill(ROWS, out, cache, generate, GEN, PATTERN, 42, batch_size=8) == summary
    assert sum(calls) == before
