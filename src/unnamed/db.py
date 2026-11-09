"""SQLite schema, migrations, and connection helpers.

Plain ``sqlite3`` is used rather than an ORM:
the schema is small, the queries are analytical, and keeping the DDL literal
makes the report's data-model section easy to write from the source.

Migrations are forward-only and idempotent. ``apply_migrations`` records the
schema version in ``schema_meta`` and applies only the steps that are missing,
so ``unnamed init`` is safe to re-run.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 2

# --------------------------------------------------------------------------- #
# Migrations
# --------------------------------------------------------------------------- #

_MIGRATION_1 = """
-- Source documents, one row per case, holding cleaned full text plus metadata.
CREATE TABLE IF NOT EXISTS cases (
    case_id         TEXT PRIMARY KEY,
    source_id       TEXT,
    source          TEXT,
    case_name       TEXT,
    court           TEXT,
    jurisdiction    TEXT,
    decision_date   TEXT,           -- ISO-8601 date
    reporter_cite   TEXT,
    docket_number   TEXT,
    full_text       TEXT,           -- NULL until a whole opinion is matched
    disposition     TEXT,
    content_hash    TEXT,
    ingested_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_cases_court ON cases (court);
CREATE INDEX IF NOT EXISTS idx_cases_date ON cases (decision_date);
CREATE INDEX IF NOT EXISTS idx_cases_content_hash ON cases (content_hash);
CREATE INDEX IF NOT EXISTS idx_cases_reporter_cite ON cases (reporter_cite);

-- Passages. char_start/char_end index into cases.full_text, and stay NULL when
-- the passage could not be located there. chunk_profile lets chunking arms coexist.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,
    case_id       TEXT NOT NULL REFERENCES cases (case_id) ON DELETE CASCADE,
    chunk_profile TEXT NOT NULL,
    chunk_index   INTEGER NOT NULL,
    char_start    INTEGER,
    char_end      INTEGER,
    text          TEXT NOT NULL,
    chunk_hash    TEXT NOT NULL,
    token_count   INTEGER,
    UNIQUE (case_id, chunk_profile, chunk_index),
    CHECK (char_end > char_start)
);

CREATE INDEX IF NOT EXISTS idx_chunks_case ON chunks (case_id);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks (chunk_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_case_profile ON chunks (case_id, chunk_profile);

-- Mapping from chunk to its row in the FAISS index. `embed_profile` names the
-- embedding configuration so the base and trained retrievers can coexist.
CREATE TABLE IF NOT EXISTS vectors (
    chunk_id      TEXT NOT NULL REFERENCES chunks (chunk_id) ON DELETE CASCADE,
    faiss_row_id  INTEGER NOT NULL,
    model_name    TEXT NOT NULL,
    dim           INTEGER NOT NULL,
    embed_profile TEXT NOT NULL DEFAULT 'default',
    embedded_at   TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (chunk_id, embed_profile),
    UNIQUE (embed_profile, faiss_row_id)
);

CREATE INDEX IF NOT EXISTS idx_vectors_profile ON vectors (embed_profile);
"""

# The vectors table was for a FAISS index that was never needed: 10,000 passages are
# searched exactly, with vectors cached in artifacts/vectors/.
_MIGRATION_2 = """
DROP INDEX IF EXISTS idx_vectors_profile;
DROP TABLE IF EXISTS vectors;
"""

MIGRATIONS: list[tuple[int, str]] = [
    (1, _MIGRATION_1),
    (2, _MIGRATION_2),
]

TABLES = [
    "cases",
    "chunks",
]


# --------------------------------------------------------------------------- #
# Connections
# --------------------------------------------------------------------------- #


def connect(path: Path | str, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a connection with the pragmas this project relies on.

    Foreign keys are off by default in SQLite and must be enabled per
    connection, otherwise the ``ON DELETE CASCADE`` rules above are inert.
    """
    path = Path(path)
    if read_only:
        if not path.exists():
            raise FileNotFoundError(f"Database not found: {path}. Run `unnamed init` first.")
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if not read_only:
        # WAL keeps long reads from blocking writes.
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
    return conn


@contextmanager
def session(path: Path | str, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    """Transactional connection: commits on success, rolls back on exception."""
    conn = connect(path, read_only=read_only)
    try:
        yield conn
        if not read_only:
            conn.commit()
    except Exception:
        if not read_only:
            conn.rollback()
        raise
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Migrations
# --------------------------------------------------------------------------- #


def _ensure_meta_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_meta (
            key        TEXT PRIMARY KEY,
            value      TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )


def get_schema_version(conn: sqlite3.Connection) -> int:
    """Return the applied schema version, or 0 for a fresh database."""
    _ensure_meta_table(conn)
    row = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
    return int(row["value"]) if row else 0


def apply_migrations(conn: sqlite3.Connection) -> list[int]:
    """Apply any migrations newer than the recorded version.

    Returns the list of versions applied, which is empty when already current.
    """
    current = get_schema_version(conn)
    applied: list[int] = []

    for version, ddl in MIGRATIONS:
        if version <= current:
            continue
        conn.executescript(ddl)
        conn.execute(
            """
            INSERT INTO schema_meta (key, value, updated_at)
            VALUES ('schema_version', ?, datetime('now'))
            ON CONFLICT (key) DO UPDATE SET value = excluded.value,
                                            updated_at = excluded.updated_at
            """,
            (str(version),),
        )
        applied.append(version)

    conn.commit()
    return applied


def init_db(path: Path | str) -> tuple[Path, list[int]]:
    """Create the database file if absent and bring the schema up to date."""
    path = Path(path)
    with session(path) as conn:
        applied = apply_migrations(conn)
    return path, applied


# --------------------------------------------------------------------------- #
# Introspection
# --------------------------------------------------------------------------- #


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Row counts for every known table; missing tables report -1."""
    counts: dict[str, int] = {}
    for table in TABLES:
        try:
            row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            counts[table] = int(row["n"])
        except sqlite3.OperationalError:
            counts[table] = -1
    return counts
