"""Recall@10 as the passage database grows: 10,000 passages, then 100,000, 1M, all of LePaRD.

The plan is docs/corpus-scaling-plan.md. Today's 10,000 passages come first, from the
database, so the 10,000 row reproduces the report. Added passages are the next most-quoted
in LePaRD (``--all-data``), or a random sample (``--random``), with text from
``passage_dict.json``. Retrieval only: no answers, checks or judging change.

On the pod, after ``scripts/pod_prepare.sh retriever`` (which writes the 5,000 test pairs):

    .venv/bin/python scripts/retrieval_scale.py --all-data data/raw/lepard/all_data.csv.gz

On the Mac, a quick check on the 500 local test pairs:

    .venv/bin/python scripts/retrieval_scale.py --random --sizes 10000,20000 \
        --models artifacts/models/retriever --bm25-sizes 10000

Passage vectors are written to ``--out`` as they are made, so a stopped run picks up where
it left off.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from unnamed import db as db_module
from unnamed.config import load_config
from unnamed.eval.scale import (
    build_pool,
    by_citations,
    count_citations,
    pool_digest,
    prefix_topk,
    read_counts,
    recall,
    shuffled,
    text_key,
    write_counts,
)
from unnamed.rag.bm25 import Bm25Index
from unnamed.runs import save_run
from unnamed.train.retriever import read_pairs

KS = [1, 5, 10]
ENCODE_CHUNK = 50_000


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_digest(name: str) -> str:
    digest = hashlib.sha256(name.encode())
    weights = Path(name) / "model.safetensors"
    if weights.exists():
        digest.update(hashlib.sha256(weights.read_bytes()).digest())
    return digest.hexdigest()[:12]


def encode_pool(
    model: Any, pool: list[tuple[str, str]], path: Path, batch_size: int
) -> tuple[np.ndarray, float]:
    """fp16 passage vectors in a file on disk, written a chunk at a time."""
    progress = path.with_suffix(".done")
    dim = model.get_embedding_dimension()
    if path.exists() and progress.exists():
        vectors = np.lib.format.open_memmap(path, mode="r+")
        done = int(progress.read_text())
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        vectors = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=(len(pool), dim)
        )
        done = 0
    started = time.perf_counter()
    for start in range(done, len(pool), ENCODE_CHUNK):
        end = min(start + ENCODE_CHUNK, len(pool))
        texts = [text for _, text in pool[start:end]]
        vectors[start:end] = model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float16)
        vectors.flush()
        progress.write_text(str(end))
        print(f"  encoded {end:,} / {len(pool):,}", flush=True)
    return vectors, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    order_from = parser.add_mutually_exclusive_group(required=True)
    order_from.add_argument("--all-data", type=Path, help="LePaRD all_data.csv.gz, for counts.")
    order_from.add_argument("--random", action="store_true", help="Add a random sample.")
    parser.add_argument("--sizes", default="10000,100000,1000000,4000000")
    parser.add_argument("--models", default=None,
                        help="Comma-separated retrievers; default: the BGE and first MiniLM.")
    parser.add_argument("--bm25-sizes", default="10000,100000",
                        help="Sizes to score BM25 at; pure-Python BM25 is slow beyond 100k.")
    parser.add_argument("--passages", type=Path, default=Path("data/raw/lepard/passage_dict.json"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=Path("artifacts/scale"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--block", type=int, default=50_000)
    args = parser.parse_args()

    cfg = load_config()
    sizes = sorted(int(size) for size in args.sizes.split(","))
    bm25_sizes = sorted(int(size) for size in args.bm25_sizes.split(",") if size)
    models = (args.models.split(",") if args.models
              else [cfg.retrieval.dense_model, cfg.train.retriever.output])

    pairs = read_pairs(cfg.paths.data_processed / "retriever" / f"{args.split}.jsonl")
    queries = [pair["query"] for pair in pairs]
    gold = [pair["passage_id"] for pair in pairs]
    print(f"{len(pairs):,} {args.split} queries", flush=True)

    with db_module.session(cfg.paths.database, read_only=True) as conn:
        rows = conn.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id").fetchall()
    core = [(row["chunk_id"], row["text"]) for row in rows]
    missing = set(gold) - {passage_id for passage_id, _ in core}
    if missing:
        raise SystemExit(f"{len(missing)} cited passages are not in the database")

    print("Reading passage texts...", flush=True)
    texts = json.loads(args.passages.read_text(encoding="utf-8"))["data"]
    if args.random:
        order = shuffled(texts, cfg.seed)
        ordering = "random"
    else:
        counts_path = args.out / "citation_counts.tsv"
        if counts_path.exists():
            counts = read_counts(counts_path)
        else:
            print("Counting citations in all_data (slow, once)...", flush=True)
            counts = count_citations(args.all_data)
            write_counts(counts, counts_path)
        order = by_citations(counts)
        ordering = "most-cited"
    pool = build_pool(core, texts, order, max(sizes))
    del texts
    sizes = sorted({min(size, len(pool)) for size in sizes})
    digest = pool_digest(pool)
    print(f"Pool: {len(pool):,} passages ({ordering}), digest {digest}", flush=True)
    keys = {passage_id: text_key(text) for passage_id, text in pool}
    ids = [passage_id for passage_id, _ in pool]

    from sentence_transformers import SentenceTransformer

    where = device()
    scores: dict[str, dict[str, dict[str, float]]] = {}
    timing: dict[str, dict[str, float]] = {}
    for name in models:
        print(f"Model {name}", flush=True)
        model = SentenceTransformer(name, device=where)
        path = args.out / f"vectors_{model_digest(name)}_{digest}.npy"
        vectors, encode_seconds = encode_pool(model, pool, path, args.batch_size)
        query_vectors = model.encode(
            queries, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        started = time.perf_counter()
        top = prefix_topk(query_vectors, vectors, sizes, max(KS), args.block, where)
        search_seconds = time.perf_counter() - started
        for size in sizes:
            ranked = [[ids[i] for i in row] for row in top[size]]
            scores.setdefault(name, {})[str(size)] = recall(ranked, gold, KS)
            scores.setdefault(f"{name} (same text counts)", {})[str(size)] = recall(
                ranked, gold, KS, keys
            )
            print(f"  {size:>9,}: Recall@10 {scores[name][str(size)]['recall@10']:.3f}", flush=True)
        timing[name] = {"encode_seconds": encode_seconds, "search_seconds": search_seconds}
        del model, vectors

    for size in (size for size in bm25_sizes if size <= len(pool)):
        print(f"BM25 at {size:,}", flush=True)
        index = Bm25Index(pool[:size], cfg.retrieval.stopwords)
        ranked = [[hit for hit, _ in index.search(query, max(KS))] for query in queries]
        scores.setdefault("bm25", {})[str(size)] = recall(ranked, gold, KS)
        print(f"  {size:>9,}: Recall@10 {scores['bm25'][str(size)]['recall@10']:.3f}", flush=True)

    record = save_run(cfg, "eval retrieval-scale", {
        "split": args.split,
        "queries": len(pairs),
        "ordering": ordering,
        "sizes": sizes,
        "pool_digest": digest,
        "device": where,
        "scores": scores,
        "timing": timing,
    })
    print(f"Run record: {record}")


if __name__ == "__main__":
    main()
