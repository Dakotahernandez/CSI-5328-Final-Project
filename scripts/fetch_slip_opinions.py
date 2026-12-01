"""Fetch the Supreme Court's slip opinions, October Terms 2016 on, from supremecourt.gov.

For each term's list page (https://www.supremecourt.gov/opinions/slipopinion/16, ...),
saves every opinion's PDF, then its text with the separate writings removed: the
syllabus and the opinion of the Court (or per curiam) are kept, concurrences and
dissents dropped. Writes data/raw/scotus2016_2026/slip/manifest.csv (term, date,
docket, case name, citation, pdf url, pages, kept characters). A stopped run picks up
from the files already saved. One request a second.

Usage: .venv/bin/python scripts/fetch_slip_opinions.py [--first 16] [--last 26]
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

SITE = "https://www.supremecourt.gov"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "scotus2016_2026" / "slip"
PAUSE = 1.0

_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_CELL = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
# OT2018 and OT2019 link into whole volumes, with the case's first page: "586BV.pdf#page=200".
_LINK = re.compile(r"href='([^']+\.pdf)(?:#page=(\d+))?'")
# A separate writing's pages carry its running header near the top: "Barrett, J.,
# concurring", "THOMAS, J., dissenting", "Statement of SOTOMAYOR, J." The Court's pages
# say "Opinion of the Court" or "Per Curiam". The syllabus's line-up ("Kagan, J., filed a
# dissenting opinion") doesn't match: there "filed" comes between.
_SEPARATE = re.compile(
    r"^\s*(?:(?:CHIEF )?JUSTICE [A-Z]+,|[A-Z][A-Za-z]+, (?:C\. )?J\.,)"
    r"(?:(?!fi?led|joined)[^\n]){0,120}?(?:concurring|dissenting)"
    r"|^\s*Statement of [A-Za-z ]+, J\.",
    re.M | re.I,
)
_WRITING_START = re.compile(
    r"^\s*(?:Chief )?Justice [A-Z][A-Za-z]+,(?:(?!fi?led)[\s\S]){0,250}?"
    r"(?:concurring|dissenting)[^.\n]*\.",
    re.M,
)
# Preliminary prints end with the Reporter's Note on revisions.
_NOTE = re.compile(r"^\s*Reporter[’']s Note", re.M)
_PROOF = re.compile(r"^\s*Page Proof Pending Publication\s*$", re.M)


def fetch(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urlopen(url, timeout=120) as response:
                data = response.read()
            time.sleep(PAUSE)
            return data
        except HTTPError as error:
            if error.code in (429, 503) and attempt < 3:
                time.sleep(30 * (attempt + 1))
                continue
            raise
    raise RuntimeError(url)


def term_rows(term: int) -> list[dict[str, str]]:
    path = OUT / "lists" / f"{term}.html"
    if not path.exists():
        try:
            page = fetch(f"{SITE}/opinions/slipopinion/{term}")
        except HTTPError as error:
            if error.code == 404:
                return []
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(page)
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = []
    for row in _ROW.findall(text):
        cells = _CELL.findall(row)
        link = _LINK.search(row)
        if len(cells) < 4 or not link:
            continue
        clean = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in cells]
        rows.append({
            "term": str(term), "date": clean[1], "docket": clean[2], "case_name": clean[3],
            "citation": clean[5] if len(clean) > 5 else "", "pdf_url": SITE + link[1],
            "start_page": link[2] or "",
        })
    return rows


def court_text(pages: list[str]) -> str:
    """The syllabus and the Court's opinion: everything before the first separate writing
    (or the Reporter's Note)."""
    kept = []
    in_opinion = False
    for index, page in enumerate(pages):
        page = _PROOF.sub("", page)
        top = "\n".join(line for line in page.splitlines() if line.strip())
        top = "\n".join(top.splitlines()[:5])
        if index > 0 and _NOTE.search(page):
            break
        if index > 0 and _SEPARATE.search(top):
            # The page where a writing begins carries its header, though the Court's
            # opinion can end partway down it.
            start = _WRITING_START.search(page)
            if start:
                kept.append(page[: start.start()])
            break
        # In a volume, the next case begins with its own syllabus.
        if in_opinion and re.search(r"^\s*Syllabus\s*$", top, re.M):
            break
        in_opinion = in_opinion or bool(re.search(r"Opinion of the Court|Per Curiam", top, re.I))
        kept.append(page)
    # A separate writing can begin partway down the last page kept:
    # "Justice Breyer, with whom Justice Sotomayor joins, dissenting."
    if kept:
        start = _WRITING_START.search(kept[-1])
        if start:
            kept[-1] = kept[-1][: start.start()]
    return "\f".join(kept)


def main() -> None:
    from pypdf import PdfReader

    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=16)
    parser.add_argument("--last", type=int, default=26)
    args = parser.parse_args()
    (OUT / "pdf").mkdir(parents=True, exist_ok=True)
    (OUT / "text").mkdir(parents=True, exist_ok=True)
    manifest = []
    for term in range(args.first, args.last + 1):
        rows = term_rows(term)
        print(f"OT{term}: {len(rows)} opinions", flush=True)
        # A case in a volume runs to the next listed case's first page (at most 150 pages).
        starts: dict[str, list[int]] = {}
        for row in rows:
            if row["start_page"]:
                starts.setdefault(row["pdf_url"], []).append(int(row["start_page"]))
        readers: dict[str, PdfReader] = {}
        for row in rows:
            name = Path(row["pdf_url"]).name
            volume = bool(row["start_page"])
            pdf = OUT / "pdf" / (f"vol_{name}" if volume else f"{term}_{name}")
            if not pdf.exists():
                pdf.write_bytes(fetch(row["pdf_url"]))
            if str(pdf) not in readers:
                readers[str(pdf)] = PdfReader(pdf)
            all_pages = readers[str(pdf)].pages
            stem = pdf.stem
            if volume:
                first = int(row["start_page"])
                later = [p for p in starts[row["pdf_url"]] if p > first]
                last = min(later[0] - 1 if later else len(all_pages), first + 150)
                all_pages = all_pages[first - 1 : last]
                stem = f"{term}_{pdf.stem.removeprefix('vol_')}_p{first}"
            pages = [page.extract_text() or "" for page in all_pages]
            text = court_text(pages)
            (OUT / "text" / f"{stem}.txt").write_text(text, encoding="utf-8")
            manifest.append(row | {"file": stem, "pages": str(len(pages)),
                                   "kept_chars": str(len(text))})
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(f"{len(manifest)} opinions, {sum(int(m['pages']) for m in manifest)} pages")


if __name__ == "__main__":
    main()
