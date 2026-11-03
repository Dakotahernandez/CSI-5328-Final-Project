"""Run-record persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from unnamed import runs
from unnamed.config import load_config


def _config(tmp_path):
    cfg = load_config()
    return cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"runs": tmp_path})})


def test_run_id_is_sortable_and_slugged():
    when = datetime(2026, 8, 27, 14, 30, 5, tzinfo=timezone.utc)
    assert runs.make_run_id("analyze clusters", when) == "20260827T143005Z_analyze-clusters"


def test_save_run_writes_provenance(tmp_path):
    cfg = _config(tmp_path)
    path = runs.save_run(cfg, "analyze clusters", {"k": 12, "silhouette": 0.41})

    record = json.loads(path.read_text())
    assert record["command"] == "analyze clusters"
    assert record["results"]["k"] == 12
    assert record["seed"] == cfg.seed
    assert record["unnamed_version"]
    # The full config is snapshotted so the arm can be reconstructed later.
    assert record["config"]["embedding"]["model"] == cfg.embedding.model


def test_save_run_honours_explicit_run_id(tmp_path):
    cfg = _config(tmp_path)
    path = runs.save_run(cfg, "analyze clusters", {}, run_id="fixed-id")
    assert path.name == "fixed-id.json"
    assert runs.load_run(path)["run_id"] == "fixed-id"


def test_serializes_paths_and_sets(tmp_path):
    cfg = _config(tmp_path)
    path = runs.save_run(cfg, "eval retrieval", {"file": Path("/tmp/x"), "ids": {"a", "b"}})
    results = runs.load_run(path)["results"]
    assert results["file"] == "/tmp/x"
    assert sorted(results["ids"]) == ["a", "b"]


def test_list_runs_filters_by_command(tmp_path):
    cfg = _config(tmp_path)
    runs.save_run(cfg, "analyze clusters", {}, run_id="20260101T000000Z_analyze-clusters")
    runs.save_run(cfg, "eval retrieval", {}, run_id="20260102T000000Z_eval-retrieval")

    assert len(runs.list_runs(cfg)) == 2
    filtered = runs.list_runs(cfg, "analyze clusters")
    assert [p.stem for p in filtered] == ["20260101T000000Z_analyze-clusters"]


def test_list_runs_newest_first(tmp_path):
    cfg = _config(tmp_path)
    runs.save_run(cfg, "eval retrieval", {}, run_id="20260101T000000Z_eval-retrieval")
    runs.save_run(cfg, "eval retrieval", {}, run_id="20260305T000000Z_eval-retrieval")
    assert runs.list_runs(cfg)[0].stem.startswith("20260305")


def test_run_records_carry_ablation_coordinates(tmp_path):
    """Ablation tables must be constructible from run records alone."""
    cfg = _config(tmp_path)
    record = json.loads(runs.save_run(cfg, "eval retrieval", {}).read_text())
    assert len(record["chunk_profile"]) == 12
    assert record["embed_profile"] == "all-MiniLM-L6-v2-384"
