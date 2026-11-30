"""Building the larger passage databases for the retrieval scaling test."""

from __future__ import annotations

import csv
import gzip

import numpy as np

from unnamed.eval.scale import (
    block_edges,
    build_pool,
    by_citations,
    count_citations,
    prefix_topk,
    read_counts,
    recall,
    shuffled,
    text_key,
    write_counts,
)

CORE = [("b_1", "beta"), ("a_1", "alpha")]
TEXTS = {"a_1": "alpha", "b_1": "beta", "c_1": "gamma", "d_1": "  ", "e_1": "epsilon"}


def test_core_comes_first_sorted_like_the_database():
    pool = build_pool(CORE, TEXTS, ["c_1", "e_1"], 10)
    assert pool[:2] == [("a_1", "alpha"), ("b_1", "beta")]
    assert [passage_id for passage_id, _ in pool[2:]] == ["c_1", "e_1"]


def test_core_alone_is_todays_database():
    assert build_pool(CORE, TEXTS, ["c_1"], 2) == sorted(CORE)


def test_added_passages_skip_core_repeats_and_empty_texts():
    pool = build_pool(CORE, TEXTS, ["a_1", "c_1", "c_1", "d_1", "missing", "e_1"], 10)
    ids = [passage_id for passage_id, _ in pool]
    assert ids == ["a_1", "b_1", "c_1", "e_1"]
    assert len(ids) == len(set(ids))


def test_pool_stops_at_size():
    assert len(build_pool(CORE, TEXTS, ["c_1", "e_1"], 3)) == 3


def test_shuffle_is_seeded():
    ids = [f"p_{i}" for i in range(50)]
    assert shuffled(ids, 42) == shuffled(list(reversed(ids)), 42)
    assert shuffled(ids, 42) != shuffled(ids, 43)


def test_citation_counts_round_trip(tmp_path):
    rows = tmp_path / "all_data.csv.gz"
    with gzip.open(rows, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dest_id", "passage_id", "destination_context"])
        writer.writerow(["1", "a_1", "text, with a comma\nand a newline"])
        writer.writerow(["2", "a_1", "more"])
        writer.writerow(["3", "c_1", "more"])
    counts = count_citations(rows)
    assert counts == {"a_1": 2, "c_1": 1}
    path = tmp_path / "counts.tsv"
    write_counts(counts, path)
    assert read_counts(path) == counts
    assert by_citations({"b": 1, "a": 1, "c": 5}) == ["c", "a", "b"]


def test_blocks_never_cross_a_size():
    assert block_edges(10, [4, 10], 3) == [(0, 3), (3, 4), (4, 7), (7, 10)]


def test_prefix_topk_matches_searching_each_size_alone():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(40, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = vectors[[3, 25, 39]] + 0.01
    top = prefix_topk(queries, vectors, [10, 30, 40], k=5, block=7)
    for size in (10, 30, 40):
        expected = np.argsort(-(queries @ vectors[:size].T), axis=1)[:, :5]
        assert (top[size] == expected).all()


def test_same_text_can_count_as_a_hit():
    keys = {"a_1": text_key("The  Rule."), "a_2": text_key("the rule."), "b_1": text_key("x")}
    ranked = [["a_2", "b_1"]]
    assert recall(ranked, ["a_1"], [1])["recall@1"] == 0.0
    assert recall(ranked, ["a_1"], [1], keys)["recall@1"] == 1.0


def test_sparse_bm25_matches_the_baseline():
    from unnamed.eval.scale import SparseBm25, term_counts
    from unnamed.rag.bm25 import Bm25Index

    rng = np.random.default_rng(1)
    words = ["court", "held", "due", "process", "speech", "search", "warrant", "the", "jury",
             "habeas", "the", "of", "commerce", "clause", "standing", "injury"]
    passages = [
        (f"p_{i:03d}", " ".join(rng.choice(words, size=int(rng.integers(3, 25)))))
        for i in range(120)
    ]
    stop = ["the", "of"]
    counts, vocab = term_counts((text for _, text in passages), stop)
    ids = [passage_id for passage_id, _ in passages]
    for size in (40, 120):
        baseline = Bm25Index(passages[:size], stop)
        sparse = SparseBm25(counts[:size], ids[:size], vocab, stop)
        for query in ["due process jury", "search warrant warrant", "commerce", "the of",
                      "unknown words only", "standing injury court held"]:
            expected = baseline.search(query, 10)
            got = sparse.search(query, 10)
            assert [hit for hit, _ in got] == [hit for hit, _ in expected], (size, query)
            assert np.allclose([s for _, s in got], [s for _, s in expected])
