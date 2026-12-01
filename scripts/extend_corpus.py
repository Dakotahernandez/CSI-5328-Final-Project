"""Build data/unnamed2026.db: the 2016 corpus plus newer Supreme Court law.

1. Copies data/unnamed.db (left untouched) to data/unnamed2026.db.
2. Adds each Supreme Court opinion from scripts/fetch_slip_opinions.py's download
   (October Terms 2018 on, from supremecourt.gov; the syllabus and the opinion of the
   Court, no concurrences or dissents) as a case, and splits it into paragraph passages
   like LePaRD's, in the same chunk profile the retrievers read.
3. Adds an ``overruled`` table from data/processed/overruled.csv, linked to a case by
   its U.S. Reports citation. verify/overruled.py blocks answers citing those cases.

Use the new database with -e config/experiments/corpus2026.yaml.
Usage: .venv/bin/python scripts/extend_corpus.py [--no-opinions]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DB = ROOT / "data" / "unnamed.db"
TARGET_DB = ROOT / "data" / "unnamed2026.db"
SLIP = ROOT / "data" / "raw" / "scotus2016_2026" / "slip"
OVERRULED = ROOT / "data" / "processed" / "overruled.csv"
COURT = "Supreme Court of the United States"
PROFILE = "lepard"
# Passage ids must be digits ("123_4") for the citation markers, and must not collide
# with LePaRD's case ids (all below 13 million): a new case is this plus its row number.
ID_OFFSET = 900_000_000
MIN_CHARS, MAX_CHARS = 150, 1200

_CITE_ONLY = re.compile(
    r"^(?:(?:See|See also|Cf\.|E\.g\.|Accord|Compare|But see)[,]?\s+)?"
    r"[^.]{0,120}?\d+\s+(?:U\.\s?S\.|S\.\s?Ct\.|F\.\s?(?:2d|3d|4th)|L\.\s?Ed\.).{0,80}$"
)
_HEADER = re.compile(r"^(?:[IVXL]+|[A-Z]|\d+|\*+|Syllabus|Opinion of the Court)\.?$")


# Running heads and other lines that aren't the opinion's prose.
_RUNNING = re.compile(
    r"^\s*(?:Cite as: .*|OCTOBER TERM, \d{4}.*|\d+ (?:OCTOBER TERM|[A-Z].* v\. ).*|\d{1,4}|"
    r"Opinion of the Court|Opinion of [A-Z]+, J\.|Per Curiam|PER CURIAM|Syllabus|"
    r"\(Slip Opinion\).*|[A-Z][A-Za-z]+, (?:C\. )?J\., (?:concurring|dissenting).*|"
    r"Statement of [A-Za-z]+, J\.|"
    r"Page Proof Pending Publication|[A-Z0-9 .,'’&()\-]+ v\. ?[A-Z0-9 .,'’&()\-]*|"
    r"[A-Z][A-Z .,'’&()\-]+)\s*$"
)
# A footnote starts at a line's beginning with its number, low on the page.
_FOOTNOTE = re.compile(
    r"^\s*\d{1,3} (?!U\. ?S\.|S\. ?Ct\.|F\. |L\. ?Ed|Stat\.|C\. ?F\. ?R)[A-Z“\"(]"
)
# Not the opinion: the print's cover, the syllabus note, counsel lists.
_NOT_OPINION = re.compile(
    r"PRELIMINARY PRINT|^NOTICE:|^NOTE:|argued the cause|on the briefs? (?:were|was)|"
    r"filed for|urging (?:reversal|affirmance)|were filed for|Reporter of Decisions"
)


def slip_text(pages: str) -> str:
    """Rebuild paragraphs from a PDF's wrapped lines, page by page (pages end at "\\f").

    PDF text keeps no indents, so a paragraph ends at a line that finishes a sentence
    well short of the page's full width.
    """
    lines: list[str] = []
    for page in pages.split("\f"):
        page_lines = [line.rstrip() for line in page.splitlines() if line.strip()]
        body = [line for line in page_lines if not _RUNNING.match(line)]
        for index, line in enumerate(body):
            if index >= 3 and _FOOTNOTE.match(line):
                body = body[:index]
                break
        lines += body
    width = sorted(len(line) for line in lines)[int(len(lines) * 0.9)] if lines else 0
    paragraphs, current = [], ""
    for line in lines:
        line = line.strip()
        if current.endswith("-") and line[:1].islower():
            current = current[:-1] + line
        else:
            current = f"{current} {line}".strip()
        if re.search(r"[.:?!”\"]$", line) and len(line) < 0.8 * width:
            paragraphs.append(current)
            current = ""
    if current:
        paragraphs.append(current)
    return "\n\n".join(p for p in paragraphs if not _NOT_OPINION.search(p))


def _sentences_within(paragraph: str, limit: int) -> list[str]:
    """Split a long paragraph at sentence ends into pieces no longer than ``limit``."""
    sentences = re.split(r"(?:(?<=[.?!])|(?<=[.?!][\"”’)]))\s+(?=[A-Z“\"(])", paragraph)
    pieces, current = [], ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def passages(text: str) -> list[str]:
    """Paragraphs of about 150 to 1,200 characters, without headers, footnotes or
    lines that are only citations."""
    # Plain text from the API wraps lines; a paragraph ends at a blank line.
    blocks = re.split(r"\n\s*\n", text)
    kept: list[str] = []
    for block in blocks:
        paragraph = " ".join(line.strip() for line in block.splitlines()).strip()
        paragraph = re.sub(r"\s+", " ", paragraph)
        if not paragraph or _HEADER.match(paragraph):
            continue
        # A footnote at the end of plain text starts with its number.
        if re.match(r"^\d{1,3}\s", paragraph) and len(paragraph) < 600:
            continue
        if _CITE_ONLY.match(paragraph) and len(paragraph) < 250:
            continue
        if paragraph.isupper():
            continue
        pieces = [paragraph]
        if len(paragraph) > MAX_CHARS:
            pieces = _sentences_within(paragraph, MAX_CHARS)
        for piece in pieces:
            if MIN_CHARS <= len(piece) <= MAX_CHARS:
                kept.append(piece)
    return kept


def _iso(date: str) -> str | None:
    match = re.match(r"(\d{1,2})/(\d{1,2})/(\d{2,4})$", date.strip())
    if not match:
        return None
    month, day, year = (int(part) for part in match.groups())
    return f"{year + 2000 if year < 100 else year:04d}-{month:02d}-{day:02d}"


def add_opinions(conn: sqlite3.Connection) -> dict[str, int]:
    with (SLIP / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    existing = {
        row[0]
        for row in conn.execute("SELECT reporter_cite FROM cases WHERE reporter_cite IS NOT NULL")
    }
    counts = {"opinions_listed": len(rows), "cases": 0, "passages": 0,
              "skipped_duplicate": 0, "skipped_no_passages": 0}
    seen: set[str] = set()
    for number, row in enumerate(rows, 1):
        cite = re.sub(r"\s+", " ", row["citation"]).strip()
        cite = cite if re.fullmatch(r"\d+ U\.S\. \d+", cite) else ""
        key = cite or row["file"]
        if key in seen or (cite and cite in existing):
            counts["skipped_duplicate"] += 1
            continue
        seen.add(key)
        raw = (SLIP / "text" / f"{row['file']}.txt").read_text(encoding="utf-8")
        chunk_texts = passages(slip_text(raw))
        if not chunk_texts:
            counts["skipped_no_passages"] += 1
            continue
        case_id = str(ID_OFFSET + number)
        full_text = "\n\n".join(chunk_texts)
        conn.execute(
            "INSERT INTO cases (case_id, source_id, source, case_name, court, decision_date, "
            "reporter_cite, docket_number, full_text, content_hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (case_id, row["file"], "supremecourt.gov", row["case_name"], COURT,
             _iso(row["date"]), cite or row["docket"], row["docket"], full_text,
             hashlib.sha256(full_text.encode()).hexdigest()),
        )
        offset = 0
        for index, text in enumerate(chunk_texts):
            conn.execute(
                "INSERT INTO chunks (chunk_id, case_id, chunk_profile, chunk_index, char_start, "
                "char_end, text, chunk_hash) VALUES (?,?,?,?,?,?,?,?)",
                (f"{case_id}_{index}", case_id, PROFILE, index, offset, offset + len(text), text,
                 hashlib.sha256(text.encode()).hexdigest()),
            )
            offset += len(text) + 2
        counts["cases"] += 1
        counts["passages"] += len(chunk_texts)
    return counts


def add_overruled(conn: sqlite3.Connection) -> dict[str, int]:
    conn.execute("DROP TABLE IF EXISTS overruled")
    conn.execute(
        "CREATE TABLE overruled (overruled_case TEXT, overruled_cite TEXT, overruling_case TEXT, "
        "overruling_cite TEXT, year INTEGER, note TEXT, case_id TEXT REFERENCES cases (case_id))"
    )
    by_cite = dict(conn.execute(
        "SELECT reporter_cite, case_id FROM cases WHERE reporter_cite LIKE '% U.S. %'"
    ).fetchall())
    with OVERRULED.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        conn.execute(
            "INSERT INTO overruled VALUES (?,?,?,?,?,?,?)",
            (row["overruled_case"], row["overruled_cite"], row["overruling_case"],
             row["overruling_cite"], int(row["year"]), row.get("note") or "",
             by_cite.get(row["overruled_cite"])),
        )
    linked = conn.execute("SELECT COUNT(*) FROM overruled WHERE case_id IS NOT NULL").fetchone()[0]
    return {"overruled_rows": len(rows), "linked_to_a_case": linked}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-opinions", action="store_true",
                        help="Only copy the database and add the overruled table.")
    args = parser.parse_args()
    shutil.copyfile(SOURCE_DB, TARGET_DB)
    conn = sqlite3.connect(TARGET_DB)
    summary: dict[str, int] = {}
    with conn:
        if not args.no_opinions:
            summary |= add_opinions(conn)
        summary |= add_overruled(conn)
    summary["cases_total"] = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    summary["passages_total"] = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    conn.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
