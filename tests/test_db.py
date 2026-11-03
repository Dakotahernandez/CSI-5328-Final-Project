"""Schema creation, migration idempotence, and referential integrity."""

from __future__ import annotations

import sqlite3

import pytest

from unnamed import db


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    db.init_db(path)
    return path


def test_init_creates_schema_and_records_version(tmp_path):
    path, applied = db.init_db(tmp_path / "fresh.db")
    assert path.exists()
    # A fresh database applies every migration in order, not just the latest.
    assert applied == [version for version, _ in db.MIGRATIONS]
    assert applied[-1] == db.SCHEMA_VERSION
    with db.session(path, read_only=True) as conn:
        assert db.get_schema_version(conn) == db.SCHEMA_VERSION


def test_init_is_idempotent(db_path):
    _, applied = db.init_db(db_path)
    assert applied == [], "re-running init must not reapply migrations"


def test_all_tables_exist(db_path):
    with db.session(db_path, read_only=True) as conn:
        counts = db.table_counts(conn)
    assert set(counts) == set(db.TABLES)
    assert all(n == 0 for n in counts.values())


def _insert_case(conn, case_id="c1", text="Opinion text."):
    conn.execute(
        "INSERT INTO cases (case_id, full_text, content_hash) VALUES (?, ?, ?)",
        (case_id, text, f"hash-{case_id}"),
    )


def test_foreign_keys_are_enforced(db_path):
    with db.session(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO chunks
                    (chunk_id, case_id, chunk_profile, chunk_index,
                     char_start, char_end, text, chunk_hash)
                VALUES ('chunk-1', 'missing-case', 'p1', 0, 0, 10, 'text', 'h')
                """
            )


def test_deleting_a_case_cascades_to_chunks(db_path):
    with db.session(db_path) as conn:
        _insert_case(conn)
        conn.execute(
            """
            INSERT INTO chunks
                (chunk_id, case_id, chunk_profile, chunk_index,
                 char_start, char_end, text, chunk_hash)
            VALUES ('chunk-1', 'c1', 'p1', 0, 0, 10, 'Opinion t', 'h1')
            """
        )
    with db.session(db_path) as conn:
        conn.execute("DELETE FROM cases WHERE case_id = 'c1'")
    with db.session(db_path, read_only=True) as conn:
        assert db.table_counts(conn)["chunks"] == 0


def test_chunk_offsets_must_be_ordered(db_path):
    with db.session(db_path) as conn:
        _insert_case(conn)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO chunks
                    (chunk_id, case_id, chunk_profile, chunk_index,
                     char_start, char_end, text, chunk_hash)
                VALUES ('bad', 'c1', 'p1', 0, 10, 5, 'x', 'h')
                """
            )


def test_vectors_unique_row_id_per_profile(db_path):
    with db.session(db_path) as conn:
        _insert_case(conn)
        conn.execute(
            """
            INSERT INTO chunks
                (chunk_id, case_id, chunk_profile, chunk_index,
                 char_start, char_end, text, chunk_hash)
            VALUES ('k1', 'c1', 'p1', 0, 0, 5, 'Opini', 'h1'),
                   ('k2', 'c1', 'p1', 1, 5, 10, 'on te', 'h2')
            """
        )
        conn.execute(
            "INSERT INTO vectors (chunk_id, faiss_row_id, model_name, dim) VALUES (?, ?, ?, ?)",
            ("k1", 0, "minilm", 384),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO vectors (chunk_id, faiss_row_id, model_name, dim) VALUES (?, ?, ?, ?)",
                ("k2", 0, "minilm", 384),
            )


def test_session_rolls_back_on_error(db_path):
    with pytest.raises(RuntimeError):
        with db.session(db_path) as conn:
            _insert_case(conn)
            raise RuntimeError("boom")
    with db.session(db_path, read_only=True) as conn:
        assert db.table_counts(conn)["cases"] == 0


def test_read_only_connection_rejects_writes(db_path):
    with db.session(db_path, read_only=True) as conn:
        with pytest.raises(sqlite3.OperationalError):
            _insert_case(conn)


def test_read_only_on_missing_database(tmp_path):
    with pytest.raises(FileNotFoundError, match="unnamed init"):
        db.connect(tmp_path / "nope.db", read_only=True)


# --------------------------------------------------------------------------- #
# Chunk profiles
# --------------------------------------------------------------------------- #


def test_two_chunk_profiles_coexist_per_case(db_path):
    """Same (case, index) under different chunking arms must not collide."""
    with db.session(db_path) as conn:
        _insert_case(conn)
        conn.executemany(
            "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, "
            "char_start, char_end, text, chunk_hash) VALUES (?, 'c1', ?, 0, 0, 7, 'Opinion', ?)",
            [("c1:pA:0000", "pA", "hA"), ("c1:pB:0000", "pB", "hB")],
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, "
                "char_start, char_end, text, chunk_hash) "
                "VALUES ('dup', 'c1', 'pA', 0, 0, 7, 'Opinion', 'hX')"
            )


def test_case_delete_cascades_across_both_profiles(db_path):
    with db.session(db_path) as conn:
        _insert_case(conn)
        conn.executemany(
            "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, "
            "char_start, char_end, text, chunk_hash) VALUES (?, 'c1', ?, 0, 0, 7, 'Opinion', ?)",
            [("c1:pA:0000", "pA", "hA"), ("c1:pB:0000", "pB", "hB")],
        )
        conn.executemany(
            "INSERT INTO vectors (chunk_id, faiss_row_id, model_name, dim, embed_profile) "
            "VALUES (?, ?, 'minilm', 384, 'default')",
            [("c1:pA:0000", 0), ("c1:pB:0000", 1)],
        )
    with db.session(db_path) as conn:
        conn.execute("DELETE FROM cases WHERE case_id = 'c1'")
    with db.session(db_path, read_only=True) as conn:
        counts = db.table_counts(conn)
    assert counts["chunks"] == 0
    assert counts["vectors"] == 0
