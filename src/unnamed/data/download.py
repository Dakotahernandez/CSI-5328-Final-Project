"""Download LePaRD and CLERC files into ``data/raw/``.

The small slice is enough to develop on a laptop. The full set is for the
training machine.
"""

from __future__ import annotations

import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

_BASE = "https://huggingface.co/datasets"
LEPARD = "rmahari/LePaRD"
CLERC = "jhu-clsp/CLERC"

SMALL_FILES: list[tuple[str, str]] = [
    (LEPARD, "top_10000_data.csv.gz"),
    (LEPARD, "passage_dict.json"),
    (CLERC, "generation/test.jsonl"),
    (CLERC, "triples/triples.train.tsv"),
    (CLERC, "collection/mapping.did2pid.tsv"),
]

FULL_FILES: list[tuple[str, str]] = [
    *SMALL_FILES,
    (LEPARD, "all_data.csv.gz"),
    (CLERC, "generation/train.jsonl"),
    (CLERC, "collection/collection.doc.tsv.gz"),
    (CLERC, "collection/collection.passage.tsv.gz"),
]

_CHUNK_BYTES = 1024 * 1024


def local_path(raw_dir: Path, repo: str, filename: str) -> Path:
    """Where one dataset file lives: ``data/raw/<dataset>/<filename>``."""
    return raw_dir / repo.split("/")[-1].lower() / filename


def download_files(
    files: Iterable[tuple[str, str]],
    raw_dir: Path,
    on_progress: Callable[[str], None] = lambda _: None,
) -> list[Path]:
    """Fetch each file once. A partial download never takes the final name."""
    paths: list[Path] = []
    for repo, filename in files:
        target = local_path(raw_dir, repo, filename)
        paths.append(target)
        if target.exists():
            on_progress(f"have {target.name}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        on_progress(f"downloading {repo}/{filename}")
        url = f"{_BASE}/{repo}/resolve/main/{filename}"
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            while chunk := response.read(_CHUNK_BYTES):
                out.write(chunk)
        partial.replace(target)
    return paths
