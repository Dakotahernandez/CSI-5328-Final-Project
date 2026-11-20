"""Persistence for analysis run outputs.

Every ``query``/``eval`` invocation writes a timestamped
JSON file to ``artifacts/runs/``. The report is written from these files, not
from memory, so each record carries enough provenance to be re-derived: the
resolved config, the seed, the package version, and the git commit.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from unnamed import __version__
from unnamed.config import Config

# Pods get the code without .git, so scripts/pod_sync.sh writes the revision here.
REVISION_FILE = ".revision.json"


def _revision_file(root: Path) -> dict[str, Any]:
    try:
        return json.loads((root / REVISION_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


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
    """Stable, sortable identifier: ``20260827T143005Z_analyze-clusters``.

    With ``UNNAMED_RUN_TAG`` set, the tag follows the time (``20260827T143005Z-pod2_...``),
    so records from machines running at once can't share a name when copied together.
    """
    when = when or datetime.now(timezone.utc)
    stamp = when.strftime("%Y%m%dT%H%M%SZ")
    tag = re.sub(r"[^A-Za-z0-9]", "", os.environ.get("UNNAMED_RUN_TAG", ""))
    slug = command.replace(" ", "-").replace("_", "-")
    return f"{stamp}-{tag}_{slug}" if tag else f"{stamp}_{slug}"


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
    if run_id is None:
        # Two runs in the same second would share an id, and the second would overwrite
        # the first. Step the id forward until it is free.
        when = datetime.now(timezone.utc)
        run_id = make_run_id(command, when)
        while (config.paths.runs / f"{run_id}.json").exists():
            when += timedelta(seconds=1)
            run_id = make_run_id(command, when)
    root = config.project_root

    from unnamed.rag.retriever import dense_model_name

    commit = _git_commit(root)
    revision = {} if commit else _revision_file(root)
    record = {
        "run_id": run_id,
        "command": command,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "unnamed_version": __version__,
        "seed": config.seed,
        "git_commit": commit or revision.get("commit"),
        "git_dirty": _git_dirty(root) if commit else revision.get("dirty"),
        # The models actually used, which the config alone only implies.
        "retriever": (
            "bm25" if config.retrieval.mode == "bm25" else dense_model_name(config)
        ),
        "generator": {
            "backend": config.generation.backend,
            "model": config.generation.model,
            "adapter": config.generation.adapter,
        },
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
