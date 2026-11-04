"""Fine-tune the retriever on LePaRD: find the passage a judge went on to cite.

Queries are the text just before a citation. Pairs are split by citing case, so
dev and test queries come from opinions the model never trained on.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sqlite3
from pathlib import Path
from typing import Any

from unnamed.config import RetrieverTrainConfig

csv.field_size_limit(10**8)

SPLITS = ("train", "dev", "test")


def split_of(citing_case: str, seed: int, dev_fraction: float, test_fraction: float) -> str:
    """Assign a citing case to a split, always the same way."""
    digest = hashlib.sha256(f"{seed}|{citing_case}".encode()).digest()
    position = int.from_bytes(digest[:8], "big") / 2**64
    if position < test_fraction:
        return "test"
    if position < test_fraction + dev_fraction:
        return "dev"
    return "train"


def prepare_pairs(
    conn: sqlite3.Connection,
    rows_path: Path,
    out_dir: Path,
    cfg: RetrieverTrainConfig,
    seed: int,
) -> dict[str, int]:
    """Write ``<split>.jsonl`` of query, passage_id, and passage. Duplicates are dropped."""
    rows_found = conn.execute("SELECT chunk_id, text FROM chunks")
    passages = {row["chunk_id"]: row["text"] for row in rows_found}
    pairs: dict[str, set[tuple[str, str]]] = {split: set() for split in SPLITS}
    with gzip.open(rows_path, "rt", newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            query = row["destination_context"].strip()
            if len(query) < cfg.min_query_chars or row["passage_id"] not in passages:
                continue
            split = split_of(row["dest_id"], seed, cfg.dev_fraction, cfg.test_fraction)
            pairs[split].add((query, row["passage_id"]))

    limits = {"train": cfg.max_train_pairs, "dev": cfg.max_dev_pairs, "test": cfg.max_test_pairs}
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split in SPLITS:
        # Sorted first, because set order changes between runs.
        chosen = sorted(pairs[split])
        random.Random(f"{seed}|{split}").shuffle(chosen)
        chosen = chosen[: limits[split]]
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            for query, passage_id in chosen:
                record = {"query": query, "passage_id": passage_id, "passage": passages[passage_id]}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        counts[split] = len(chosen)
    return counts


def read_pairs(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def train_retriever(
    base_model: str, pairs_path: Path, out_dir: Path, cfg: RetrieverTrainConfig, seed: int
) -> dict[str, Any]:
    """Train with in-batch negatives. A batch never holds one passage twice,
    because that passage would be scored as a wrong answer for its own query."""
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    pairs = read_pairs(pairs_path)
    dataset = Dataset.from_list(
        [{"anchor": pair["query"], "positive": pair["passage"]} for pair in pairs]
    )
    model = SentenceTransformer(base_model)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_ratio,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=seed,
        save_strategy="no",
        logging_steps=50,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=MultipleNegativesRankingLoss(model),
    )
    result = trainer.train()
    model.save(str(out_dir))
    return {"pairs": len(pairs), "training_loss": result.training_loss, "model": str(out_dir)}
