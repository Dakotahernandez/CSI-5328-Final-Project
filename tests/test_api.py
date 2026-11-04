"""HTTP API contract for the GUI."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from unnamed import db
from unnamed.api.app import app, config, generator, mount_frontend
from unnamed.config import load_config
from unnamed.rag.generate import GeneratorError

client = TestClient(app)


def test_health_carries_the_disclaimer():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "not legal advice" in response.json()["disclaimer"]


def test_ask_without_a_model_says_so_instead_of_inventing_an_answer():
    response = client.post("/api/ask", json={"question": "What is hearsay?"})
    assert response.status_code == 503
    assert "No answering model" in response.json()["detail"]


def test_ask_rejects_an_empty_question():
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_search_rejects_an_empty_question():
    assert client.post("/api/search", json={"question": ""}).status_code == 422


def _use_database(path, mode="bm25"):
    cfg = load_config()
    cfg = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(update={"database": path}),
            "retrieval": cfg.retrieval.model_copy(update={"mode": mode}),
        }
    )
    app.dependency_overrides[config] = lambda: cfg


def _seeded_database(tmp_path):
    path = tmp_path / "test.db"
    db.init_db(path)
    with db.session(path) as conn:
        conn.execute(
            "INSERT INTO cases (case_id, case_name, court, full_text, content_hash) VALUES "
            "('c1', 'A v. B', 'United States Court of Appeals for the Fifth Circuit', "
            "'Whole opinion.', 'h')"
        )
        conn.executemany(
            "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, text, chunk_hash) "
            "VALUES (?, 'c1', 'p', ?, ?, ?)",
            [
                ("10_0", 0, "Hearsay is an out of court statement.", "h0"),
                ("10_1", 1, "The contract was signed in March.", "h1"),
                ("10_2", 2, "Damages were limited by the statute.", "h2"),
            ],
        )
    return path


def test_search_returns_ranked_passages_with_their_case(tmp_path):
    _use_database(_seeded_database(tmp_path))
    try:
        response = client.post("/api/search", json={"question": "What is hearsay?"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    results = response.json()["results"]
    assert [r["passage_id"] for r in results] == ["10_0"]
    assert results[0]["rank"] == 1
    assert results[0]["case"]["court_label"] == "5th Cir."


def test_search_with_no_matching_words_returns_nothing(tmp_path):
    _use_database(_seeded_database(tmp_path))
    try:
        response = client.post("/api/search", json={"question": "zebra"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["results"] == []


class _Model:
    def __init__(self, reply):
        self.reply = reply

    def generate(self, prompt):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _ask_with(tmp_path, reply):
    _use_database(_seeded_database(tmp_path))
    app.dependency_overrides[generator] = lambda: _Model(reply)
    try:
        return client.post("/api/ask", json={"question": "What is hearsay?"})
    finally:
        app.dependency_overrides.clear()


def test_supported_answer_comes_back_with_its_sources(tmp_path):
    response = _ask_with(tmp_path, "It is an out of court statement [10_0].")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["sources"][0]["passage_id"] == "10_0"


def test_rejected_answer_text_never_leaves_the_server(tmp_path):
    response = _ask_with(tmp_path, "See Smith v. Jones, 123 F.3d 456 [10_0].")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "blocked"
    assert body["answer"] is None
    assert "raw_answer" not in body
    assert body["problems"]


def test_model_failure_is_reported(tmp_path):
    response = _ask_with(tmp_path, GeneratorError("server down"))
    assert response.status_code == 502
    assert "server down" in response.json()["detail"]


def test_search_without_a_database_says_so(tmp_path):
    _use_database(tmp_path / "absent.db")
    try:
        response = client.post("/api/search", json={"question": "hearsay"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503


def test_case_lookup_returns_the_whole_case(tmp_path):
    _use_database(_seeded_database(tmp_path))
    try:
        response = client.get("/api/cases/c1")
        missing = client.get("/api/cases/nope")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["full_text"] == "Whole opinion."
    assert response.json()["court_label"] == "5th Cir."
    assert missing.status_code == 404


def test_case_lookup_without_a_database_says_so(tmp_path):
    _use_database(tmp_path / "absent.db")
    try:
        response = client.get("/api/cases/c1")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503


def test_built_frontend_is_served_at_the_root(tmp_path):
    (tmp_path / "index.html").write_text("<title>GUI</title>")
    target = FastAPI()
    mount_frontend(target, tmp_path)
    assert "GUI" in TestClient(target).get("/").text


def test_missing_frontend_build_is_not_an_error(tmp_path):
    target = FastAPI()
    mount_frontend(target, tmp_path / "absent")
    assert TestClient(target).get("/").status_code == 404
