"""Training data preparation."""

from __future__ import annotations

import csv
import gzip
import json
import random
from collections import Counter

import pytest

from unnamed import db
from unnamed.config import load_config
from unnamed.eval.retrieval import recall_at_k
from unnamed.rag.results import CaseSummary, SearchResult
from unnamed.train.generator import (
    add_markers,
    build_example,
    clean_target,
    encode_example,
    prepare_examples,
    split_sentences,
)
from unnamed.train.retriever import prepare_pairs, read_pairs, split_of

SEED = 42
PATTERN = load_config().verify.citation_markers.pattern


def _generator_cfg(**changes):
    return load_config().train.generator.model_copy(update={"context": "opinion", **changes})


def _retriever_cfg(**changes):
    return load_config().train.retriever.model_copy(update=changes)


@pytest.fixture
def lepard(tmp_path):
    path = tmp_path / "test.db"
    db.init_db(path)
    rows = tmp_path / "rows.csv.gz"
    with gzip.open(rows, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, ["dest_id", "passage_id", "destination_context"])
        writer.writeheader()
        for case in range(300):
            context = f"The court in case number {case} went on to say that"
            writer.writerow({"dest_id": case, "passage_id": "p1", "destination_context": context})
            writer.writerow({"dest_id": case, "passage_id": "p1", "destination_context": context})
        writer.writerow({"dest_id": 1, "passage_id": "p1", "destination_context": "short"})
        writer.writerow({"dest_id": 1, "passage_id": "gone", "destination_context": "x" * 40})
    with db.session(path) as conn:
        conn.execute("INSERT INTO cases (case_id) VALUES ('c')")
        conn.execute(
            "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, text, chunk_hash) "
            "VALUES ('p1', 'c', 'p', 0, 'Passage text.', 'h')"
        )
        conn.commit()
        yield conn, rows, tmp_path / "pairs"


def test_split_is_stable_and_near_its_fractions():
    assert split_of("case", SEED, 0.05, 0.05) == split_of("case", SEED, 0.05, 0.05)
    counts = Counter(split_of(str(i), SEED, 0.05, 0.05) for i in range(20000))
    assert 0.04 < counts["test"] / 20000 < 0.06
    assert 0.04 < counts["dev"] / 20000 < 0.06


def test_pairs_drop_duplicates_short_queries_and_unknown_passages(lepard):
    conn, rows, out = lepard
    counts = prepare_pairs(conn, rows, out, _retriever_cfg(), SEED)
    assert sum(counts.values()) == 300
    train = read_pairs(out / "train.jsonl")
    assert train[0]["passage"] == "Passage text."
    assert all(pair["passage_id"] == "p1" for pair in train)


def test_citing_cases_never_cross_splits(lepard):
    conn, rows, out = lepard
    prepare_pairs(conn, rows, out, _retriever_cfg(), SEED)
    train = {pair["query"] for pair in read_pairs(out / "train.jsonl")}
    test = {pair["query"] for pair in read_pairs(out / "test.jsonl")}
    dev = {pair["query"] for pair in read_pairs(out / "dev.jsonl")}
    assert not train & test and not train & dev and not dev & test


def test_pair_limits_apply_and_output_repeats(lepard):
    conn, rows, out = lepard
    cfg = _retriever_cfg(max_train_pairs=10)
    assert prepare_pairs(conn, rows, out, cfg, SEED)["train"] == 10
    first = (out / "train.jsonl").read_text()
    prepare_pairs(conn, rows, out, cfg, SEED)
    assert (out / "train.jsonl").read_text() == first


def test_recall_at_k():
    ranked = [["a", "b"], ["c", "a"], ["x", "y"]]
    assert recall_at_k(ranked, ["a", "a", "a"], [1, 2]) == {
        "recall@1": pytest.approx(1 / 3),
        "recall@2": pytest.approx(2 / 3),
    }


ROW = {
    "previous_text": "x" * 5000 + "END OF CONTEXT",
    "gold_text": (
        "As held in Lauritzen, 514 F.2d 561, 563 (8th Cir. 1975), it stands. See 9 U.S. 1."
    ),
    "citations": [["514 F.2d 561", "whole"], ["9 U.S. 1", "whole"]],
    "short_citations": ["514 F.2d 561\n\nExcerpt one.", "9 U.S. 1\n\nExcerpt two."],
}


def test_markers_land_after_the_whole_citation():
    text = add_markers(ROW["gold_text"], {"514 F.2d 561": "11_1", "9 U.S. 1": "22_2"})
    assert "514 F.2d 561, 563 (8th Cir. 1975) [11_1], it stands" in text
    assert "See 9 U.S. 1 [22_2]." in text


def test_answerable_example_shows_its_sources_and_cites_them():
    cfg = _generator_cfg(oracle_fraction=0.999999)
    example = build_example(ROW, ["Distractor text."], cfg, PATTERN, random.Random(1))
    assert example["answerable"]
    assert "Excerpt one." in example["prompt"] and "Excerpt two." in example["prompt"]
    assert example["prompt"].count("Distractor text.") == cfg.sources - 2
    assert "(8th Cir. 1975) [" in example["completion"]
    assert "END OF CONTEXT" in example["prompt"]


def test_refusal_example_hides_the_sources_and_targets_the_refusal():
    cfg = _generator_cfg(oracle_fraction=0.000001)
    example = build_example(ROW, ["Distractor text."], cfg, PATTERN, random.Random(1))
    assert not example["answerable"]
    assert "Excerpt one." not in example["prompt"]
    assert example["completion"] == cfg.refusal


def test_example_with_nothing_supported_is_dropped():
    row = ROW | {"gold_text": "See Other v. Case, 1 F.3d 2."}
    cfg = _generator_cfg(oracle_fraction=0.999999)
    assert build_example(row, ["Distractor."], cfg, PATTERN, random.Random(1)) is None


def test_targets_keep_only_supported_sentences():
    source = SearchResult(
        rank=1, score=1.0, passage_id="11_1", text="Hearsay is excluded here.",
        char_start=None, char_end=None,
        case=CaseSummary(
            case_id="1", case_name="A v. B", reporter_cite="9 U.S. 1",
            court=None, decision_date=None,
        ),
    )
    text = (
        "A v. B, 9 U.S. 1 [11_1], governs. See Other v. Case, 1 F.3d 2. "
        "“Hearsay is never allowed.” The rule follows."
    )
    expected = "A v. B, 9 U.S. 1 [11_1], governs. The rule follows."
    assert clean_target(text, [source], PATTERN) == expected
    assert clean_target("See Other v. Case, 1 F.3d 2.", [source], PATTERN) is None


def test_sentences_do_not_split_inside_citations():
    text = "In Smith v. Jones, 5 F. Supp. 2d 1 (D. Colo. 1999), it held so. Next point."
    assert split_sentences(text) == [
        "In Smith v. Jones, 5 F. Supp. 2d 1 (D. Colo. 1999), it held so.",
        "Next point.",
    ]


def test_prepare_examples_mixes_answers_and_refusals(tmp_path):
    rows = tmp_path / "rows.jsonl"
    lines = [
        ROW
        | {
            "gold_text": f"The court relied on {i} U.S. 1 for this.",
            "citations": [[f"{i} U.S. 1", "x"]],
            "short_citations": [f"{i} U.S. 1\n\nText {i}."],
        }
        for i in range(200)
    ]
    rows.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    out = tmp_path / "out.jsonl"
    summary = prepare_examples(rows, out, _generator_cfg(min_answer_words=0), PATTERN, SEED)
    assert 120 < summary["answerable"] < 190
    # Refusals stay near one for every four answers, the 80/20 mix.
    assert abs(summary["refusals"] - summary["answerable"] / 4) <= 2
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(written) == summary["answerable"] + summary["refusals"]


class _Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return messages[0]["content"]

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(char) for char in text]}


def test_loss_covers_only_the_answer():
    encoded = encode_example(_Tokenizer(), {"prompt": "prompt", "completion": "answer"}, 64)
    answer_len = sum(label != -100 for label in encoded["labels"])
    assert answer_len == len("answer") + len("<turn|>\n")
    assert encoded["labels"][-answer_len:] == encoded["input_ids"][-answer_len:]


def test_too_long_example_is_skipped_rather_than_cut():
    assert encode_example(_Tokenizer(), {"prompt": "p" * 500, "completion": "answer"}, 64) is None


def test_answers_that_are_mostly_citations_are_dropped(tmp_path):
    rows = tmp_path / "rows.jsonl"
    lines = [
        ROW
        | {
            "gold_text": f"See {i} U.S. 1.",
            "citations": [[f"{i} U.S. 1", "x"]],
            "short_citations": [f"{i} U.S. 1\n\nText {i}."],
        }
        for i in range(50)
    ]
    rows.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    summary = prepare_examples(rows, tmp_path / "out.jsonl", _generator_cfg(), PATTERN, SEED)
    assert summary["answerable"] == 0
    assert summary["dropped_too_short"] > 30


def test_question_context_replaces_the_opinion_and_skips_rows_without_one(tmp_path):
    rows = tmp_path / "rows.jsonl"
    lines = [
        ROW
        | {
            "gold_text": f"The court relied on {i} U.S. 1 for this rule, which "
            "explains in detail what the parties must show before the court can act.",
            "citations": [[f"{i} U.S. 1", "x"]],
            "short_citations": [f"{i} U.S. 1\n\nText {i}."],
        }
        for i in range(40)
    ]
    rows.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    questions = {i: f"What must parties show, number {i}?" for i in range(0, 40, 2)}
    out = tmp_path / "out.jsonl"
    cfg = _generator_cfg(context="question", min_answer_words=0)
    summary = prepare_examples(rows, out, cfg, PATTERN, SEED, questions)
    assert summary["skipped_no_question"] == 20
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert written
    for example in written:
        assert "What must parties show, number" in example["prompt"]
        assert "END OF CONTEXT" not in example["prompt"]


class _Ranker:
    """Ranks the passages in a fixed order for every query."""

    def __init__(self, order):
        self.order = order

    def rank_all(self, queries, k):
        return [self.order[:k] for _ in queries]


def test_hard_negatives_skip_top_ranks_and_the_cited_case():
    from unnamed.train.retriever import mine_negatives

    order = ["p0", "p1", "same_case", "p3", "p4", "p5"]
    case_of = {"p0": "a", "p1": "b", "same_case": "own", "p3": "c", "p4": "d", "p5": "e",
               "cited": "own"}
    texts = {pid: f"text {pid}" for pid in case_of}
    pairs = [{"query": f"q{i}", "passage_id": "cited", "passage": "x"} for i in range(30)]
    cfg = _retriever_cfg(negative_ranks=(2, 6))
    mined, skipped = mine_negatives(pairs, _Ranker(order), case_of, texts, cfg, SEED)
    assert skipped == 0 and len(mined) == 30
    chosen = {pair["negative_id"] for pair in mined}
    assert chosen <= {"p1", "p3", "p4", "p5"}
    assert all(pair["negative"] == texts[pair["negative_id"]] for pair in mined)


def test_pair_without_any_usable_negative_is_skipped():
    from unnamed.train.retriever import mine_negatives

    case_of = {"p0": "own", "p1": "own", "cited": "own"}
    pairs = [{"query": "q", "passage_id": "cited", "passage": "x"}]
    mined, skipped = mine_negatives(
        pairs, _Ranker(["p0", "p1"]), case_of, dict.fromkeys(case_of, "t"),
        _retriever_cfg(negative_ranks=(1, 3)), SEED,
    )
    assert mined == [] and skipped == 1


def test_negative_ranks_must_be_ordered():
    with pytest.raises(Exception, match="negative_ranks"):
        _retriever_cfg().model_validate({**_retriever_cfg().model_dump(), "negative_ranks": [9, 3]})


def test_reciprocal_rank_fusion_rewards_agreement():
    from unnamed.eval.retrieval import reciprocal_rank_fusion

    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]], top=3)
    assert fused[0] == "b"
    assert set(fused) <= {"a", "b", "c", "d"}
    assert fused.index("b") < fused.index("d")


class _QwenLikeTokenizer(_Tokenizer):
    """Renders a chat the way Qwen's template does, and knows about thinking."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=True):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
            if not enable_thinking:
                text += "<think>\n\n</think>\n\n"
        return text


def test_end_of_turn_comes_from_the_template():
    from unnamed.train.generator import turn_end

    assert turn_end(_QwenLikeTokenizer()) == "<|im_end|>\n"
    # A template that can't render an answer falls back to Gemma 4's.
    assert turn_end(_Tokenizer()) == "<turn|>\n"


def test_prompts_are_rendered_with_thinking_off():
    from unnamed.rag.generate import chat_text

    text = chat_text(_QwenLikeTokenizer(), [{"role": "user", "content": "Q"}], True)
    assert text.endswith("<think>\n\n</think>\n\n")
    # A template without the setting still renders.
    assert chat_text(_Tokenizer(), [{"role": "user", "content": "Q"}], True) == "Q"


def test_loss_covers_the_models_own_end_of_turn():
    encoded = encode_example(
        _QwenLikeTokenizer(), {"prompt": "p", "completion": "answer"}, 512, end="<|im_end|>\n"
    )
    answer_len = sum(label != -100 for label in encoded["labels"])
    assert answer_len == len("answer<|im_end|>\n")


def test_lora_goes_on_the_text_model_only():
    from unnamed.train.generator import lora_targets

    class Model:
        def __init__(self, names):
            self._names = names

        def named_modules(self):
            return [(name, None) for name in self._names]

    gemma = Model(["model.language_model.layers.0.self_attn.q_proj",
                   "model.vision_tower.layers.0.self_attn.q_proj"])
    qwen = Model(["model.layers.0.self_attn.q_proj"])
    assert "language_model" in lora_targets(gemma)
    assert lora_targets(qwen) == r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)"


def test_all_layer_lora_adds_the_mlp():
    import re

    from unnamed.train.generator import lora_targets

    class Model:
        def named_modules(self):
            return [("model.layers.0.self_attn.q_proj", None), ("model.layers.0.mlp.up_proj", None)]

    pattern = lora_targets(Model(), "all")
    assert re.fullmatch(pattern, "model.layers.0.mlp.down_proj")
    assert re.fullmatch(pattern, "model.layers.0.self_attn.o_proj")
    assert not re.fullmatch(lora_targets(Model()), "model.layers.0.mlp.down_proj")
