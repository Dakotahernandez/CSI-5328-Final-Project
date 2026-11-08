"""CLI surface: init/doctor behaviour and the stability of the command tree."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from unnamed.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "unnamed" in result.stdout


def test_help_lists_pipeline_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ["embed", "index", "query", "ask", "eval", "serve", "doctor"]:
        assert command in result.stdout


def test_init_creates_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.stdout
    assert "Ready" in result.stdout


def test_config_validate():
    result = runner.invoke(app, ["config", "validate"])
    assert result.exit_code == 0
    assert "Config valid" in result.stdout


def test_config_show_unknown_section():
    result = runner.invoke(app, ["config", "show", "nonsense"])
    assert result.exit_code == 1


def test_config_missing_file_exits_cleanly():
    result = runner.invoke(app, ["--config", "does/not/exist.yaml", "config", "validate"])
    assert result.exit_code == 1
    assert "Config not found" in result.stdout


def test_doctor_json_is_parseable():
    result = runner.invoke(app, ["doctor", "--json"])
    # Exit code 1 is legitimate here when optional groups are missing; the
    # contract under test is that --json always emits valid JSON.
    assert result.exit_code in (0, 1)
    report = json.loads(result.stdout)
    assert "dependencies" in report
    assert "device" in report
    assert report["python"]["ok"] is True


@pytest.mark.parametrize(
    "command",
    [
        ["embed"],
        ["index", "build"],
    ],
)
def test_unbuilt_commands_exit_with_notice(command):
    """Unbuilt commands exit 2 with a message, never a traceback."""
    result = runner.invoke(app, command)
    assert result.exit_code == 2, f"{command} -> {result.stdout}"
    assert "not implemented yet" in result.stdout
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_serve_starts_the_api_on_the_requested_port(monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    result = runner.invoke(app, ["serve", "--port", "8123"])
    assert result.exit_code == 0, result.stdout
    assert calls == [(("unnamed.api.app:app",), {"host": "127.0.0.1", "port": 8123})]


def test_eval_generation_without_a_model_says_so():
    result = runner.invoke(app, ["eval", "generation"])
    assert result.exit_code == 1
    assert "No model is set up" in result.stdout


def test_eval_generation_rejects_an_unknown_arm():
    result = runner.invoke(app, ["eval", "generation", "--arms", "nope"])
    assert result.exit_code == 1
    assert "Unknown arms" in result.stdout


def test_ask_without_a_model_says_so():
    result = runner.invoke(app, ["ask", "What is hearsay?"])
    assert result.exit_code == 1
    assert "No model is set up" in result.stdout


def test_missing_group_hint_keeps_extras_marker():
    """Rich markup must not swallow the `[group]` in the pip install hint."""
    result = runner.invoke(app, ["doctor"])
    if "incomplete" in result.stdout:
        assert "[" in result.stdout and "]'" in result.stdout


def test_disclaimer_is_available():
    result = runner.invoke(app, ["disclaimer"])
    assert result.exit_code == 0
    assert "not legal advice" in result.stdout


def test_doctor_reports_verification_stack():
    result = runner.invoke(app, ["doctor", "--json"])
    report = json.loads(result.stdout)
    assert report["verify"]["citation_markers"] is True


def test_doctor_flags_4bit_without_torch(tmp_path):
    """quantize_4bit needs CUDA; without torch it is unverifiable, so warn."""
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        pytest.skip("on a CUDA machine 4-bit is allowed, so there is nothing to flag")
    overlay = tmp_path / "q.yaml"
    overlay.write_text("generation:\n  quantize_4bit: true\n")
    result = runner.invoke(app, ["--experiment", str(overlay), "doctor", "--json"])
    report = json.loads(result.stdout)
    blob = " ".join(report["problems"] + report["warnings"])
    assert "quantize_4bit" in blob and "bitsandbytes" in blob


def test_doctor_exposes_profiles():
    result = runner.invoke(app, ["doctor", "--json"])
    report = json.loads(result.stdout)
    assert len(report["profiles"]["chunk_profile"]) == 12
    assert report["profiles"]["embed_profile"].endswith("-384")


def test_split_gold_command(tmp_path):
    gold = tmp_path / "gold.jsonl"
    lines = [
        {"id": f"a{i}", "question": f"Q{i}?", "relevant_case_ids": ["c1"]} for i in range(5)
    ] + [{"id": "u0", "question": "Unanswerable?", "relevant_case_ids": []},
         {"id": "u1", "question": "Also unanswerable?", "relevant_case_ids": []}]
    gold.write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    result = runner.invoke(app, ["eval", "split-gold", "--questions", str(gold), "--json"])
    assert result.exit_code == 0, result.stdout
    summary = json.loads(result.stdout)
    assert summary["total"] == 7
    # Second run without --force refuses: the split is stable by design.
    result = runner.invoke(app, ["eval", "split-gold", "--questions", str(gold)])
    assert result.exit_code == 1
    assert "already carry a split" in result.stdout
