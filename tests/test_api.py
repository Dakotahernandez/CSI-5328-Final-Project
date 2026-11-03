"""HTTP API contract for the GUI."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from unnamed import db
from unnamed.api.app import app, database_path, mount_frontend

client = TestClient(app)


def test_health_carries_the_disclaimer():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "not legal advice" in response.json()["disclaimer"]


def test_ask_reports_not_built_instead_of_inventing_an_answer():
    response = client.post("/api/ask", json={"question": "What is hearsay?"})
    assert response.status_code == 501
    assert "not built" in response.json()["detail"]


def test_ask_rejects_an_empty_question():
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_search_reports_not_built_instead_of_inventing_results():
    response = client.post("/api/search", json={"question": "What is hearsay?"})
    assert response.status_code == 501
    assert "not built" in response.json()["detail"]


def test_search_rejects_an_empty_question():
    assert client.post("/api/search", json={"question": ""}).status_code == 422


def _use_database(path):
    app.dependency_overrides[database_path] = lambda: path


def test_case_lookup_returns_the_whole_case(tmp_path):
    path = tmp_path / "test.db"
    db.init_db(path)
    with db.session(path) as conn:
        conn.execute(
            "INSERT INTO cases (case_id, case_name, full_text, content_hash) "
            "VALUES ('c1', 'A v. B', 'Whole opinion.', 'h')"
        )
    _use_database(path)
    try:
        response = client.get("/api/cases/c1")
        missing = client.get("/api/cases/nope")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["full_text"] == "Whole opinion."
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
