"""HTTP API contract for the GUI."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from unnamed.api.app import app, mount_frontend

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


def test_built_frontend_is_served_at_the_root(tmp_path):
    (tmp_path / "index.html").write_text("<title>GUI</title>")
    target = FastAPI()
    mount_frontend(target, tmp_path)
    assert "GUI" in TestClient(target).get("/").text


def test_missing_frontend_build_is_not_an_error(tmp_path):
    target = FastAPI()
    mount_frontend(target, tmp_path / "absent")
    assert TestClient(target).get("/").status_code == 404
