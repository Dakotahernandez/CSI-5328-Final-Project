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


def test_a_saved_reply_counts_only_for_the_same_prompt(tmp_path):
    from unnamed.train.distill import _digest, read_replies

    cache = tmp_path / "replies.jsonl"
    cache.write_text(
        json.dumps({"index": 0, "prompt": _digest("P"), "reply": "kept"}) + "\n"
        + json.dumps({"index": 1, "prompt": _digest("old prompt"), "reply": "stale"}) + "\n",
        encoding="utf-8",
    )
    assert read_replies(cache, {0: "P", 1: "new prompt"}) == {0: "kept"}


# Round 2: on-topic distractors.
HARD = "A rule about hearsay offered for its truth, from another case."
SIMILAR = {row["question"]: [f"{HARD} {n}" for n in range(3)] for row in ROWS}
GEN_HARD = GEN.model_copy(update={"hard_distractors": 0.5})


def test_without_similar_passages_prompts_are_built_as_before():
    # Same random draws, so round 1's training file and reply cache still match.
    assert build_prompts(ROWS, GEN, 42) == build_prompts(ROWS, GEN_HARD, 42, similar=None)
    assert all(e["hard_ids"] == [] for e in build_prompts(ROWS, GEN, 42, similar=SIMILAR))


def test_some_distractors_are_on_topic_and_marked():
    prompts = build_prompts(ROWS, GEN_HARD, 42, similar=SIMILAR)
    with_hard = [e for e in prompts if e["hard_ids"]]
    assert len(with_hard) > len(prompts) // 2
    for example in with_hard:
        texts = {s["passage_id"]: s["text"] for s in example["sources"]}
        assert all(texts[i].startswith(HARD) for i in example["hard_ids"])
        assert not set(example["hard_ids"]) & set(example["oracle_ids"])


def test_an_on_topic_prompt_with_no_excerpt_is_a_refusal_only_if_the_teacher_refuses(tmp_path):
    prompts = build_prompts(ROWS, GEN_HARD, 42, similar=SIMILAR)
    hard_only = {e["prompt"] for e in prompts if not e["oracle_ids"] and e["hard_ids"]}
    assert hard_only
    asked = []

    def generate(batch):
        asked.extend(batch)
        return ["The sources do not support an answer." for _ in batch]

    out = tmp_path / "train.jsonl"
    distill(ROWS, out, tmp_path / "replies.jsonl", generate, GEN_HARD, PATTERN, 42,
            batch_size=8, similar=SIMILAR)
    assert hard_only <= set(asked)  # the teacher saw them
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert all("sources" in r and "allowed_ids" in r for r in rows)


def test_a_reply_may_cite_an_on_topic_passage_when_there_is_no_excerpt():
    from unnamed.train.distill import allowed_ids

    example = _example(oracle=())
    assert allowed_ids(example) == {"100_1", "200_2"}
    assert allowed_ids(_example()) == {"100_1"}


def test_find_similar_skips_the_rows_own_cases():
    import numpy as np

    from unnamed.train.distill import find_similar

    rows = [
        {"question": "q1", "citations": [["1 U.S. 1", ""]],
         "short_citations": ["1 U.S. 1\n\nown text"]},
        {"question": "q2", "citations": [["2 U.S. 2", ""]],
         "short_citations": ["2 U.S. 2\n\nother text"]},
    ]

    def encode(texts):
        return np.asarray([[1.0, 0.0] if "own" in t or t == "q1" else [0.0, 1.0] for t in texts])

    similar = find_similar(rows, encode, top_k=5)
    assert similar["q1"] == ["other text"]
    assert similar["q2"] == ["own text"]


def test_refusals_stay_a_fifth_when_few_prompts_show_only_unrelated_passages(tmp_path):
    prompts = build_prompts(ROWS, GEN_HARD, 42, similar=SIMILAR)
    by_prompt = {e["prompt"]: e for e in prompts}

    def generate(batch):
        replies = []
        for prompt in batch:
            example = by_prompt[prompt]
            if example["oracle_ids"] and int(prompt.split("What is rule ")[1][:3]) % 3:
                replies.append(GROUNDED.replace("100_1", example["oracle_ids"][0]))
            else:
                replies.append("The sources do not support an answer.")
        return replies

    out = tmp_path / "train.jsonl"
    summary = distill(ROWS, out, tmp_path / "replies.jsonl", generate, GEN_HARD, PATTERN, 42,
                      batch_size=8, similar=SIMILAR)
    wanted = round(summary["answers"] * 0.25)
    refusals = summary["refusals_passages_fell_short"] + summary["refusals_only_distractors"]
    assert summary["refusals_only_distractors"] < wanted // 2
    assert refusals == wanted
