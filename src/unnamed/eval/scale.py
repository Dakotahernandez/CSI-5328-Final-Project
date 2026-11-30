"""Recall@k as the passage database grows (docs/corpus-scaling-plan.md).

Every result in the report searches LePaRD's 10,000 most-cited passages. This builds
larger databases that keep those 10,000 and add the next passages of LePaRD, and scores
the same held-out queries against each. Every query's cited passage is one of the
10,000, so it stays in every database; only the competition grows.

The databases are nested: the first N passages of one ordered pool. So the pool is
encoded once, and one pass over it scores every size.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

csv.field_size_limit(10**8)

_SPACE = re.compile(r"\s+")


def count_citations(rows_path: Path) -> Counter[str]:
    """How many times later judges quoted each passage, from LePaRD's ``all_data.csv.gz``."""
    counts: Counter[str] = Counter()
    with gzip.open(rows_path, "rt", newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle)
        column = next(reader).index("passage_id")
        for row in reader:
            if len(row) > column:
                counts[row[column]] += 1
    return counts


def write_counts(counts: Mapping[str, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for passage_id, count in counts.items():
            out.write(f"{passage_id}\t{count}\n")


def read_counts(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            passage_id, _, count = line.rstrip("\n").partition("\t")
            counts[passage_id] = int(count)
    return counts


def by_citations(counts: Mapping[str, int]) -> list[str]:
    """Most-quoted first; ties by id, so the order never changes between runs."""
    return sorted(counts, key=lambda passage_id: (-counts[passage_id], passage_id))


def shuffled(ids: Iterable[str], seed: int) -> list[str]:
    order = sorted(ids)
    random.Random(f"{seed}|scale").shuffle(order)
    return order


def build_pool(
    core: list[tuple[str, str]],
    texts: Mapping[str, str],
    order: Iterable[str],
    size: int,
) -> list[tuple[str, str]]:
    """The core passages (today's database), then passages from ``order`` up to ``size``.

    Core passages come first, sorted by id as the database sorts them, so the first
    ``len(core)`` rows are exactly the database the report measured. Added passages skip
    the core, repeats, and empty texts.
    """
    pool = sorted(core)
    seen = {passage_id for passage_id, _ in pool}
    for passage_id in order:
        if len(pool) >= size:
            break
        if passage_id in seen:
            continue
        text = (texts.get(passage_id) or "").strip()
        if not text:
            continue
        seen.add(passage_id)
        pool.append((passage_id, text))
    return pool


def pool_digest(pool: list[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for passage_id, text in pool:
        digest.update(f"{passage_id}\0{text}\0".encode())
    return digest.hexdigest()[:16]


def text_key(text: str) -> str:
    """Passages with the same words, ignoring case and spacing, share a key."""
    return hashlib.sha1(_SPACE.sub(" ", text).strip().lower().encode()).hexdigest()


def block_edges(total: int, sizes: list[int], block: int) -> list[tuple[int, int]]:
    """Blocks of at most ``block`` rows that never cross a size boundary."""
    stops = sorted({size for size in sizes if 0 < size < total} | {total})
    edges: list[tuple[int, int]] = []
    start = 0
    for stop in stops:
        while start < stop:
            end = min(start + block, stop)
            edges.append((start, end))
            start = end
    return edges


def prefix_topk(
    queries: Any,
    vectors: Any,
    sizes: list[int],
    k: int,
    block: int = 50_000,
    device: str = "cpu",
) -> dict[int, Any]:
    """For each size N, the indices of each query's top ``k`` among the first N vectors.

    ``queries`` and ``vectors`` are normalized, so a dot product is the cosine. Returns
    numpy arrays of shape (queries, k), best first.
    """
    import numpy as np
    import torch

    total = len(vectors)
    wanted = sorted({min(size, total) for size in sizes})
    q = torch.as_tensor(np.asarray(queries, dtype=np.float32), device=device)
    best_scores = torch.full((len(q), 0), float("-inf"), device=device)
    best_index = torch.zeros((len(q), 0), dtype=torch.long, device=device)
    results: dict[int, Any] = {}
    for start, end in block_edges(total, wanted, block):
        part = torch.as_tensor(np.asarray(vectors[start:end], dtype=np.float32), device=device)
        scores = q @ part.T
        top = min(k, end - start)
        block_scores, block_index = torch.topk(scores, top, dim=1)
        merged_scores = torch.cat([best_scores, block_scores], dim=1)
        merged_index = torch.cat([best_index, block_index + start], dim=1)
        keep = min(k, merged_scores.shape[1])
        best_scores, order = torch.topk(merged_scores, keep, dim=1)
        best_index = torch.gather(merged_index, 1, order)
        if end in wanted:
            results[end] = best_index.cpu().numpy()
    return {size: results[min(size, total)] for size in sizes}


def recall(
    ranked: Iterable[list[str]],
    gold: list[str],
    ks: list[int],
    keys: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Recall@k. With ``keys`` (passage id to ``text_key``), a passage with the same text
    as the cited one also counts: LePaRD sometimes stores one quote under two ids."""
    hits = dict.fromkeys(ks, 0)
    total = 0
    for results, answer in zip(ranked, gold, strict=True):
        total += 1
        for k in ks:
            top = results[:k]
            if keys is None:
                hits[k] += answer in top
            else:
                hits[k] += answer in top or keys[answer] in {keys[pid] for pid in top}
    return {f"recall@{k}": hits[k] / total if total else 0.0 for k in ks}


def term_counts(texts: Iterable[str], stopwords: Iterable[str] = ()) -> tuple[Any, dict[str, int]]:
    """Each passage's word counts, as a sparse matrix (passages by words), and the words.

    Tokenized exactly as the BM25 baseline tokenizes (``unnamed.rag.bm25.tokenize``), so
    a prefix of the rows is the baseline's index over that many passages.
    """
    from array import array

    import numpy as np
    from scipy import sparse

    from unnamed.rag.bm25 import tokenize

    stop = frozenset(stopwords)
    vocab: dict[str, int] = {}
    indptr = array("q", [0])
    indices = array("i")
    data = array("i")
    for text in texts:
        for word, count in Counter(tokenize(text, stop)).items():
            indices.append(vocab.setdefault(word, len(vocab)))
            data.append(count)
        indptr.append(len(indices))
    counts = sparse.csr_matrix(
        (np.frombuffer(data, dtype=np.int32), np.frombuffer(indices, dtype=np.int32),
         np.frombuffer(indptr, dtype=np.int64)),
        shape=(len(indptr) - 1, len(vocab)),
    )
    return counts, vocab


class SparseBm25:
    """The BM25 baseline (rank_bm25's BM25Okapi) as one sparse matrix.

    Same scores and the same tie-breaking as ``unnamed.rag.bm25.Bm25Index``, but each
    query is one matrix product, so millions of passages are searchable. ``counts`` holds
    the first N rows of ``term_counts``; idf and average length come from those rows only.
    """

    def __init__(
        self,
        counts: Any,
        ids: list[str],
        vocab: Mapping[str, int],
        stopwords: Iterable[str] = (),
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        import numpy as np

        self._ids = ids
        self._vocab = vocab
        self._stopwords = frozenset(stopwords)
        # Work on one float copy throughout, so the weights line up with its entries.
        matrix = counts.astype(np.float64, copy=True)
        matrix.sort_indices()
        n = matrix.shape[0]
        lengths = np.asarray(matrix.sum(axis=1)).ravel()
        avgdl = lengths.sum() / n
        df = np.bincount(matrix.indices, minlength=matrix.shape[1])
        seen = df > 0
        idf = np.zeros(matrix.shape[1])
        idf[seen] = np.log(n - df[seen] + 0.5) - np.log(df[seen] + 0.5)
        floor = epsilon * idf[seen].mean()
        idf[seen & (idf < 0)] = floor
        tf = matrix.data
        row_len = np.repeat(lengths, np.diff(matrix.indptr))
        matrix.data = (
            idf[matrix.indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * row_len / avgdl))
        )
        self._matrix = matrix.tocsc()

    def search(self, question: str, top_k: int) -> list[tuple[str, float]]:
        import numpy as np

        from unnamed.rag.bm25 import tokenize

        counts = Counter(
            self._vocab[word]
            for word in tokenize(question, self._stopwords)
            if word in self._vocab and self._vocab[word] < self._matrix.shape[1]
        )
        if not counts:
            return []
        columns = np.fromiter(counts.keys(), dtype=np.int64)
        times = np.fromiter(counts.values(), dtype=np.float64)
        scores = np.asarray(self._matrix[:, columns] @ times).ravel()
        positive = np.flatnonzero(scores > 0)
        if len(positive) > top_k:
            cut = np.partition(scores[positive], -top_k)[-top_k]
            positive = positive[scores[positive] >= cut]
        order = sorted(positive, key=lambda i: (-scores[i], self._ids[i]))
        return [(self._ids[i], float(scores[i])) for i in order[:top_k]]
