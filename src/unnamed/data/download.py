"""Download LePaRD and CLERC files into ``data/raw/``.

The small slice is enough to develop on a laptop. The full set is for the
training machine.
"""

from __future__ import annotations

import http.client
import urllib.error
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

OPINIONS_FILE: tuple[str, str] = (CLERC, "collection/collection.doc.tsv.gz")
GENERATOR_TRAIN_FILE: tuple[str, str] = (CLERC, "generation/train.jsonl")

FULL_FILES: list[tuple[str, str]] = [
    *SMALL_FILES,
    OPINIONS_FILE,
    (LEPARD, "all_data.csv.gz"),
    (CLERC, "generation/train.jsonl"),
    (CLERC, "collection/collection.passage.tsv.gz"),
]

_CHUNK_BYTES = 1024 * 1024
_MAX_ATTEMPTS = 8
_RETRYABLE = (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError)


def local_path(raw_dir: Path, repo: str, filename: str) -> Path:
    """Where one dataset file lives: ``data/raw/<dataset>/<filename>``."""
    return raw_dir / repo.split("/")[-1].lower() / filename


def _fetch_rest(url: str, partial: Path) -> bool:
    """Continue ``partial`` from where it stopped. True once it is complete."""
    have = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            # A server that ignores the range sends the whole file from the start.
            resumed = response.status == 206
            remaining = response.headers.get("Content-Length")
            written = 0
            with partial.open("ab" if resumed else "wb") as out:
                while chunk := response.read(_CHUNK_BYTES):
                    out.write(chunk)
                    written += len(chunk)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and have:  # Nothing left to send: already complete.
            return True
        raise
    return remaining is None or written == int(remaining)


def download_files(
    files: Iterable[tuple[str, str]],
    raw_dir: Path,
    on_progress: Callable[[str], None] = lambda _: None,
) -> list[Path]:
    """Fetch each file once, continuing any partial download.

    A partial download never takes the final name, so a finished name means a
    finished file.
    """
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
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                if _fetch_rest(url, partial):
                    break
                failure: object = "connection ended early"
            except urllib.error.HTTPError:
                raise
            except _RETRYABLE as exc:
                failure = exc
            on_progress(f"retrying {filename} ({attempt}/{_MAX_ATTEMPTS}): {failure}")
        else:
            raise RuntimeError(
                f"Could not finish {filename}. Run the command again to continue from "
                f"{partial.stat().st_size if partial.exists() else 0} bytes."
            )
        partial.replace(target)
    return paths
