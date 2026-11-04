"""Load LePaRD passages, and matching whole cases from CLERC, into the database.

LePaRD names the cited case and gives the passage a judge cited, but not the
opinion around it. CLERC holds whole opinions under the same case ids, so it
fills in ``cases.full_text``. A case or passage that cannot be matched keeps
NULL there, and the GUI simply has less to show.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sqlite3
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

CHUNK_PROFILE = "lepard"
CLERC_DOCS_URL = (
    "https://huggingface.co/datasets/jhu-clsp/CLERC/resolve/main/"
    "collection/collection.doc.tsv.gz"
)
_YEAR_SUFFIX = re.compile(r"\s*\((\d{4})\)\s*$")
_COMMIT_EVERY = 200

csv.field_size_limit(10**8)


def reporter_cite(name: str, full_cite: str) -> str | None:
    """Pull ``165 F.3d 1062`` out of ``United States v. Harris, 165 F.3d 1062 (1999)``."""
    cite = _YEAR_SUFFIX.sub("", full_cite).strip()
    if cite.startswith(f"{name}, "):
        cite = cite[len(name) + 2 :]
    elif ", " in cite:
        cite = cite.rsplit(", ", 1)[-1]
    return cite or None


def find_passage(passage: str, full_text: str) -> tuple[int, int] | None:
    """Locate a passage in an opinion, tolerating whitespace differences."""
    start = full_text.find(passage)
    if start >= 0:
        return start, start + len(passage)
    words = passage.split()
    if not words:
        return None
    match = re.search(r"\s+".join(re.escape(word) for word in words), full_text)
    return match.span() if match else None


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_passages(conn: sqlite3.Connection, rows_path: Path, passages_path: Path) -> dict[str, int]:
    """Store each cited case and passage once. Safe to run again."""
    cases: dict[str, tuple[str, ...]] = {}
    passage_cases: dict[str, str] = {}
    with gzip.open(rows_path, "rt", newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            case_id = row["source_id"]
            passage_cases[row["passage_id"]] = case_id
            if case_id not in cases:
                cases[case_id] = (
                    case_id,
                    "lepard",
                    row["source_name"] or None,
                    row["source_court"] or None,
                    row["source_date"] or None,
                    reporter_cite(row["source_name"], row["source_cite"]),
                )

    with passages_path.open(encoding="utf-8") as handle:
        texts = json.load(handle)["data"]

    conn.executemany(
        """
        INSERT INTO cases (case_id, source, case_name, court, decision_date, reporter_cite)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT (case_id) DO UPDATE SET
            case_name = excluded.case_name, court = excluded.court,
            decision_date = excluded.decision_date, reporter_cite = excluded.reporter_cite
        """,
        cases.values(),
    )
    stored = 0
    for passage_id, case_id in passage_cases.items():
        text = (texts.get(passage_id) or "").strip()
        if not text:
            continue
        index = int(passage_id.rsplit("_", 1)[-1])
        conn.execute(
            """
            INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, text, chunk_hash)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (chunk_id) DO UPDATE SET
                text = excluded.text, chunk_hash = excluded.chunk_hash
            """,
            (passage_id, case_id, CHUNK_PROFILE, index, text, _hash(text)),
        )
        stored += 1
    conn.commit()
    return {"cases": len(cases), "passages": stored}


@contextmanager
def open_clerc_documents(local: Path) -> Iterator[Iterable[bytes]]:
    """CLERC opinions from a local copy if present, otherwise streamed unsaved."""
    if local.exists():
        with gzip.open(local, "rb") as lines:
            yield lines
        return
    with urllib.request.urlopen(CLERC_DOCS_URL, timeout=60) as response:
        with gzip.GzipFile(fileobj=response) as lines:
            yield lines


def load_full_text(
    conn: sqlite3.Connection,
    lines: Iterable[bytes],
    on_progress: Callable[[int, int], None] = lambda _found, _total: None,
) -> dict[str, int]:
    """Keep the CLERC opinions for stored cases and locate their passages.

    ``lines`` are ``case_id<TAB>text`` records. Everything else is skipped, so
    the large collection never has to be kept on disk.
    """
    missing = {
        row["case_id"]
        for row in conn.execute("SELECT case_id FROM cases WHERE full_text IS NULL")
    }
    total = len(missing)
    found = located = 0
    for line in lines:
        if not missing:
            break
        raw_id, _, raw_text = line.partition(b"\t")
        case_id = raw_id.decode("utf-8", errors="replace")
        if case_id not in missing:
            continue
        missing.discard(case_id)
        text = raw_text.decode("utf-8", errors="replace").rstrip("\r\n")
        conn.execute(
            "UPDATE cases SET full_text = ?, content_hash = ? WHERE case_id = ?",
            (text, _hash(text), case_id),
        )
        passages = conn.execute(
            "SELECT chunk_id, text FROM chunks WHERE case_id = ?", (case_id,)
        ).fetchall()
        for passage in passages:
            span = find_passage(passage["text"], text)
            if span:
                located += 1
                conn.execute(
                    "UPDATE chunks SET char_start = ?, char_end = ? WHERE chunk_id = ?",
                    (*span, passage["chunk_id"]),
                )
        found += 1
        if found % _COMMIT_EVERY == 0:
            conn.commit()
            on_progress(found, total)
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    on_progress(found, total)
    return {"cases_wanted": total, "cases_found": found, "passages_located": located}
