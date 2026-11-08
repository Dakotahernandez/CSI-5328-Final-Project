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
    return load_config().train.generator.model_copy(update=changes)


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
