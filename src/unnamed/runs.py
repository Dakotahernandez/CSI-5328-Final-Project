"""Persistence for analysis run outputs.

Every ``query``/``eval`` invocation writes a timestamped
JSON file to ``artifacts/runs/``. The report is written from these files, not
from memory, so each record carries enough provenance to be re-derived: the
resolved config, the seed, the package version, and the git commit.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from unnamed import __version__
from unnamed.config import Config


def _git_commit(root: Path) -> str | None:
    """Best-effort short SHA of the working tree; None outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def _git_dirty(root: Path) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def make_run_id(command: str, when: datetime | None = None) -> str:
    """Stable, sortable identifier: ``20260827T143005Z_analyze-clusters``."""
    when = when or datetime.now(timezone.utc)
    stamp = when.strftime("%Y%m%dT%H%M%SZ")
    slug = command.replace(" ", "-").replace("_", "-")
    return f"{stamp}_{slug}"


def _default(obj: Any) -> Any:
    """JSON fallback for Path, datetime, set, and numpy scalars."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    if hasattr(obj, "item"):  # numpy scalar
        return obj.item()
    if hasattr(obj, "tolist"):  # numpy array
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_run(
    config: Config,
    command: str,
    payload: dict[str, Any],
    *,
    run_id: str | None = None,
) -> Path:
    """Write a run record and return its path.

    Args:
        config: Resolved config, snapshotted into the record for provenance.
        command: Command name, e.g. ``"eval retrieval"``.
        payload: The command's own results.
        run_id: Override the generated id, for callers that need to reference
            the id before writing.
    """
    run_id = run_id or make_run_id(command)
    root = config.project_root

    from unnamed.embed import profiles

    record = {
        "run_id": run_id,
        "command": command,
        # Ablation tables must be constructible from run records alone.
        "chunk_profile": profiles.compute_chunk_profile(config.chunking),
        "embed_profile": profiles.compute_embed_profile(config.embedding),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "unnamed_version": __version__,
        "seed": config.seed,
        "git_commit": _git_commit(root),
        "git_dirty": _git_dirty(root),
        "config_sources": [str(p) for p in config.source_files],
        "config": config.model_dump(mode="json"),
        "results": payload,
    }

    config.paths.runs.mkdir(parents=True, exist_ok=True)
    out_path = config.paths.runs / f"{run_id}.json"
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, default=_default, ensure_ascii=False)
    return out_path


def load_run(path: Path | str) -> dict[str, Any]:
    """Read a previously saved run record."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def list_runs(config: Config, command: str | None = None) -> list[Path]:
    """Run files newest first, optionally filtered by command slug."""
    if not config.paths.runs.exists():
        return []
    paths = sorted(config.paths.runs.glob("*.json"), reverse=True)
    if command:
        slug = command.replace(" ", "-").replace("_", "-")
        paths = [p for p in paths if p.stem.endswith(f"_{slug}")]
    return paths
