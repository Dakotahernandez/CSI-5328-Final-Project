"""Judge a sheet one answer at a time, instead of in a spreadsheet.

The same answer often appears on several rows: with the model set not to sample, the
`rag` and `full` modes of one setup write the same text from the same sources. Judging
it once and filling in every row saves work and keeps the labels consistent. The key
file is never read, so the judge still can't tell which setup wrote an answer.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path

from unnamed.eval.generation import JUDGMENTS, SHEET_FIELDS
from unnamed.verify.checks import expand_marker_lists

# A source on the sheet starts "[passage_id] Case name, cite" on its own line.
_SOURCE_START = re.compile(r"(?:^|\n\n)(?=\[\d+(?:_\d+)?\] )")
_SOURCE_ID = re.compile(r"^\[(\d+(?:_\d+)?)\]")


@dataclass
class Group:
    """One distinct answer, and every row of the sheet that holds it."""

    question: str
    answer: str
    sources: str
    rows: list[dict[str, str]]

    @property
    def judged(self) -> bool:
        return all((row.get("judgment") or "").strip() for row in self.rows)


def read_sheet(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    missing = [name for name in SHEET_FIELDS if rows and name not in rows[0]]
    if missing:
        raise ValueError(f"{path} is not a judging sheet: no column {missing[0]!r}")
    return rows


def write_sheet(path: Path, rows: list[dict[str, str]]) -> None:
    """Write to a temporary file first, so a crash can't leave half a sheet."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, SHEET_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def group_rows(rows: list[dict[str, str]]) -> list[Group]:
    """Distinct answers in the order they first appear, so two judges see the same order."""
    groups: dict[tuple[str, str, str], Group] = {}
    for row in rows:
        key = (row["question"], row["answer"], row["sources"])
        if key not in groups:
            groups[key] = Group(*key, rows=[])
        groups[key].rows.append(row)
    return list(groups.values())


def record(group: Group, judgment: str, judge: str, note: str) -> None:
    if judgment not in JUDGMENTS:
        raise ValueError(f"judgment must be one of {sorted(JUDGMENTS)}, got {judgment!r}")
    for row in group.rows:
        row.update(judgment=judgment, judge=judge, note=note)


def split_sources(sources: str, answer: str, marker_pattern: str) -> tuple[list[str], list[str]]:
    """The sources the answer cites, and the rest, each as it appears on the sheet."""
    cited_ids = set(re.findall(marker_pattern, expand_marker_lists(answer)))
    cited: list[str] = []
    others: list[str] = []
    for block in _SOURCE_START.split(sources):
        if not block.strip():
            continue
        match = _SOURCE_ID.match(block)
        (cited if match and match[1] in cited_ids else others).append(block)
    return cited, others
