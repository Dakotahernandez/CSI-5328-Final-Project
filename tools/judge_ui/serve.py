#!/usr/bin/env python3
"""Local web page for judging answer sheets by hand, one answer at a time.

    python3 tools/judge_ui/serve.py            # then open http://localhost:8765

Reads every blind sheet in artifacts/judging/*.csv and never reads a .key.json file, so
the page can't show which system wrote an answer. Every answer starts blank for the human
judge. The AI first pass (<sheet>-aiflags.csv, or the AI's own columns on older sheets)
can be shown beside an answer as a hint, and can be turned off; it is never copied into
the human judge's sheets.

The same answer often appears on several rows, and on several sheets. It is judged once
and the label goes on every row that holds it, as `unnamed eval judge` does.

Each judgment is saved to disk as soon as it is made, in
artifacts/judging/human/<JUDGE>/judgments.json, and every sheet it touches is written
out again as artifacts/judging/human/<JUDGE>/<sheet>.csv: the same columns as the
original sheet, so `unnamed eval score-judgments` and `unnamed eval agreement` read it
with the original key file. The original sheets are never changed.

Standard library only; no install needed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIELDS = ["item", "question", "answer", "sources", "judgment", "judge", "note"]
JUDGMENTS = {"correct", "partial", "wrong"}
csv.field_size_limit(sys.maxsize)
LOCK = threading.Lock()
AI_SUFFIX = "-aiflags"
RANK = {"major": 3, "minor": 2, "none": 1, "": 0}


def load_ai_pass(sheet_dir: Path, rows_by_sheet: dict[str, list]) -> dict[str, dict]:
    """The AI first pass for each distinct answer, as a hint only.

    New sheets: <sheet>-aiflags.csv with item, ai_verdict, flag (major/none), reason.
    Older sheets: the AI's own judgment/note columns on the sheet itself. There a
    `wrong` verdict counts as a major flag and `partial` as a minor one. When an answer's
    rows disagree, the most serious flag wins.
    """
    hints: dict[str, dict] = {}

    def offer(gid: str, verdict: str, flag: str, reason: str, sheet: str, note: str = "") -> None:
        # Sheets come newest first, so a newer sheet's AI pass is kept over an older one.
        old = hints.get(gid)
        if old is None or (old["from"] == sheet and RANK.get(flag, 0) > RANK.get(old["flag"], 0)):
            hints[gid] = {"verdict": verdict, "flag": flag, "reason": reason, "from": sheet,
                          "note": note}

    for name, rows in rows_by_sheet.items():
        flags_path = sheet_dir / f"{name}{AI_SUFFIX}.csv"
        flags: dict[str, dict] = {}
        if flags_path.exists():
            with flags_path.open(newline="", encoding="utf-8") as handle:
                flags = {r.get("item", ""): r for r in csv.DictReader(handle)}
        for row in rows:
            f = flags.get(row["item"])
            if f:
                verdict = (f.get("ai_verdict") or "").strip().lower()
                flag = (f.get("flag") or "").strip().lower() or "none"
                offer(row["_gid"], verdict, flag, (f.get("reason") or "").strip(), name,
                      (f.get("note") or "").strip())
            elif "(ai)" in (row.get("judge") or "").lower() and (row.get("judgment") or "").strip():
                verdict = row["judgment"].strip().lower()
                flag = {"wrong": "major", "partial": "minor"}.get(verdict, "none")
                offer(row["_gid"], verdict, flag, (row.get("note") or "").strip(), name)
    return hints


def group_id(question: str, answer: str, sources: str) -> str:
    """The id used before 2026-12-01: exact question, answer and every source."""
    return hashlib.sha1("\x00".join((question, answer, sources)).encode()).hexdigest()[:16]


_SOURCE_START = re.compile(r"(?:^|\n\n)(?=\[\d+(?:_\d+)?\] )")
_SOURCE_ID = re.compile(r"^\[(\d+(?:_\d+)?)\]")
_MARKERS = re.compile(r"\[([\d_,;\s]+)\]")


def cited_ids(answer: str) -> set[str]:
    ids = set()
    for inner in _MARKERS.findall(answer):
        ids |= {p.strip() for p in re.split(r"\s*[,;]\s*", inner) if re.fullmatch(r"\d+(?:_\d+)?", p.strip())}
    return ids


def norm(text: str) -> str:
    return " ".join(text.split())


def answer_id(question: str, answer: str, sources: str) -> tuple[str, int]:
    """One id per answer to judge, and how many retrieved sources it cites.

    Two rows are the same answer to judge when the question and answer match (ignoring
    whitespace) and they cite the same source passages. Sources the answer doesn't cite
    can't change the judgment (rule 2), so they don't split an answer in two.
    """
    cited = cited_ids(answer)
    blocks = []
    for block in _SOURCE_START.split(sources):
        match = _SOURCE_ID.match(block.strip())
        if match and match[1] in cited:
            blocks.append(norm(block))
    key = "\x00".join([norm(question), norm(answer), *sorted(blocks)])
    return hashlib.sha1(key.encode()).hexdigest()[:16], len(blocks)


def load_sheets(sheet_dir: Path) -> tuple[list[dict], dict[str, dict], dict[str, list]]:
    """Sheets newest first, distinct answers by id, and each sheet's rows."""
    sheets, groups, rows_by_sheet = [], {}, {}
    paths = sorted(sheet_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in paths:
        if path.stem.endswith(AI_SUFFIX):
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or any(name not in rows[0] for name in ("item", "question", "answer", "sources")):
            continue
        name = path.stem
        order: list[str] = []
        for row in rows:
            row["_old"] = group_id(row["question"], row["answer"], row["sources"])
            gid, n_cited = answer_id(row["question"], row["answer"], row["sources"])
            row["_gid"] = gid
            if gid not in groups:
                groups[gid] = {
                    "question": row["question"],
                    "answer": row["answer"],
                    "sources": row["sources"],
                    "cited": n_cited,
                    "rows": 0,
                }
            groups[gid]["rows"] += 1
            if gid not in order:
                order.append(gid)
        rows_by_sheet[name] = rows
        sheets.append({"name": name, "rows": len(rows), "groups": order})
    return sheets, groups, rows_by_sheet


def read_priority(path: Path, rows_by_sheet: dict[str, list]) -> list[dict]:
    """Answers to judge first, in file order: [{gid, tier}], each answer once.

    A .csv names rows: a tier column, a sheet column (name or path) and a row-id column
    (headers containing "tier", "sheet", and "item" or "row"). Any other file is a plain
    list of sheet names, one per line, meaning every answer on those sheets, tier 1.
    """
    if not path.exists():
        return []
    by_item = {name: {row["item"]: row["_gid"] for row in rows} for name, rows in rows_by_sheet.items()}
    out: list[dict] = []
    seen: set[str] = set()

    def add(gid: str | None, tier: str) -> None:
        if gid and gid not in seen:
            seen.add(gid)
            out.append({"gid": gid, "tier": tier or "1"})

    def sheet_name(text: str) -> str:
        return Path(text.strip()).name.removesuffix(".csv")

    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            cols = [c for c in (reader.fieldnames or [])]
            pick = lambda *keys: next((c for c in cols if any(k in c.lower() for k in keys)), None)
            tier_col, sheet_col, item_col = pick("tier"), pick("sheet", "path", "file"), pick("item", "row")
            if not (sheet_col and item_col):
                print(f"warning: {path} needs a sheet column and a row-id column; got {cols}")
                return []
            for row in reader:
                items = by_item.get(sheet_name(row[sheet_col] or ""), {})
                add(items.get((row[item_col] or "").strip()), (row.get(tier_col) or "").strip() if tier_col else "1")
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            for row in rows_by_sheet.get(sheet_name(line.split("#", 1)[0]), []):
                add(row["_gid"], "1")
    return out


def safe_judge(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", name or "")[:40]
    if not cleaned:
        raise ValueError("judge name must use letters, digits, - or _")
    return cleaned


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class State:
    def __init__(self, sheet_dir: Path, out_dir: Path, priority: Path, only: Path):
        self.sheet_dir, self.out_dir, self.priority, self.only = sheet_dir, out_dir, priority, only
        self.no_hints = False
        self.sheets, self.groups, self.rows = load_sheets(sheet_dir)
        self.old_to_new = {row["_old"]: row["_gid"] for rows in self.rows.values() for row in rows}
        self.sheets_of: dict[str, set[str]] = {}
        for sheet in self.sheets:
            for gid in sheet["groups"]:
                self.sheets_of.setdefault(gid, set()).add(sheet["name"])

    def allowed(self) -> set[tuple[str, str]] | None:
        """Rows to judge, as (sheet, item), from the --only file; None means every row.

        The file is a CSV with a sheet column (name or path; header containing "sheet",
        "path" or "file") and a row-id column (header containing "item" or "row"). It is
        read fresh each time, so a new list takes effect on reload.
        """
        if not self.only or not self.only.exists():
            return None
        with self.only.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            cols = reader.fieldnames or []
            pick = lambda *keys: next((c for c in cols if any(k in c.lower() for k in keys)), None)
            sheet_col, item_col = pick("sheet", "path", "file"), pick("item", "row")
            if not (sheet_col and item_col):
                print(f"warning: {self.only} needs a sheet column and a row-id column; got {cols}")
                return None
            return {
                (Path((r[sheet_col] or "").strip()).name.removesuffix(".csv"), (r[item_col] or "").strip())
                for r in reader
            }

    def view(self) -> tuple[list[dict], dict[str, dict]]:
        """Sheets and answers limited to the --only rows, when there is such a list."""
        allowed = self.allowed()
        if allowed is None:
            return self.sheets, self.groups
        keep = {row["_gid"] for name, rows in self.rows.items() for row in rows
                if (name, row["item"]) in allowed}
        sheets = []
        for sheet in self.sheets:
            groups = [g for g in sheet["groups"] if g in keep]
            if groups:
                rows = sum(1 for row in self.rows[sheet["name"]] if (sheet["name"], row["item"]) in allowed)
                sheets.append({"name": sheet["name"], "rows": rows, "groups": groups})
        return sheets, {g: v for g, v in self.groups.items() if g in keep}

    def store(self, judge: str) -> Path:
        return self.out_dir / judge / "judgments.json"

    def load(self, judge: str) -> dict:
        """This judge's verdicts by answer id. Verdicts saved under the older, stricter
        ids are carried over; where two of them now fall on one answer, the later wins.
        The file as it was before that is kept once as judgments.before-merge.json."""
        path = self.store(judge)
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        if all(key in self.groups or key == "_unmatched" for key in raw):
            return raw
        backup = path.with_name("judgments.before-merge.json")
        if not backup.exists():
            shutil.copyfile(path, backup)
        merged: dict = {}
        merged["_unmatched"] = dict(raw.pop("_unmatched", {}))
        for key, entry in raw.items():
            new = key if key in self.groups else self.old_to_new.get(key)
            if new is None:
                merged.setdefault("_unmatched", {})[key] = entry
                continue
            if new not in merged or entry.get("at", "") > merged[new].get("at", ""):
                merged[new] = entry
        if not merged["_unmatched"]:
            del merged["_unmatched"]
        write_atomic(path, json.dumps(merged, indent=1))
        return merged

    def export(self, judge: str, judgments: dict, sheets: set[str] | None = None) -> None:
        """Write each sheet with this judge's labels, in the original sheet's columns.
        With an --only list, a sheet holds only its listed rows, so it can be scored."""
        allowed = self.allowed()
        for name, rows in self.rows.items():
            if allowed is not None:
                rows = [row for row in rows if (name, row["item"]) in allowed]
            if sheets is not None and name not in sheets:
                continue
            if not any(row["_gid"] in judgments for row in rows):
                continue
            out = []
            for row in rows:
                j = judgments.get(row["_gid"], {})
                out.append(
                    {
                        "item": row["item"],
                        "question": row["question"],
                        "answer": row["answer"],
                        "sources": row["sources"],
                        "judgment": j.get("judgment", ""),
                        "judge": judge if j else "",
                        "note": j.get("note", ""),
                    }
                )
            path = self.out_dir / judge / f"{name}.csv"
            tmp = path.with_suffix(".csv.tmp")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, FIELDS)
                writer.writeheader()
                writer.writerows(out)
            os.replace(tmp, path)
            # No answer key is ever copied here: the judge's folder stays blind. To score,
            # see tools/judge_ui/README.md.

    def save(self, judge: str, entries: dict) -> dict:
        with LOCK:
            judgments = self.load(judge)
            touched: set[str] = set()
            for gid, entry in entries.items():
                if gid not in self.groups:
                    continue
                if entry is None or not entry.get("judgment"):
                    judgments.pop(gid, None)
                else:
                    if entry["judgment"] not in JUDGMENTS:
                        raise ValueError(f"judgment must be one of {sorted(JUDGMENTS)}")
                    judgments[gid] = {
                        "judgment": entry["judgment"],
                        "note": (entry.get("note") or "").strip(),
                        "at": entry.get("at") or time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    # How the verdict was made ("own", "agree_ai", "near") and the AI
                    # verdict on screen at that moment, if one was shown.
                    for key in ("via", "ai_verdict"):
                        if entry.get(key):
                            judgments[gid][key] = str(entry[key])[:40]
                touched |= self.sheets_of.get(gid, set())
            write_atomic(self.store(judge), json.dumps(judgments, indent=1))
            self.export(judge, judgments, touched)
            return judgments


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data, code: int = 200) -> None:
            self.send(code, json.dumps(data).encode())

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/data":
                    # Read the AI pass fresh each time, so flags written later show up on reload.
                    ai = {} if state.no_hints else load_ai_pass(state.sheet_dir, state.rows)
                    sheets, groups = state.view()
                    first = [p for p in read_priority(state.priority, state.rows) if p["gid"] in groups]
                    ai = {g: v for g, v in ai.items() if g in groups}
                    self.send_json({"sheets": sheets, "groups": groups, "ai": ai, "priority": first,
                                    "only": str(state.only) if state.allowed() is not None else None})
                elif url.path == "/api/judgments":
                    judge = safe_judge(query.get("judge", [""])[0])
                    self.send_json({"judge": judge, "judgments": state.load(judge),
                                    "out_dir": str(state.out_dir / judge)})
                else:
                    self.send(404, b"not found", "text/plain")
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)

        def do_POST(self):
            url = urlparse(self.path)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                judge = safe_judge(body.get("judge", ""))
                if url.path == "/api/judge":
                    judgments = state.save(judge, body.get("entries", {}))
                    self.send_json({"ok": True, "count": len(judgments)})
                elif url.path == "/api/export":
                    with LOCK:
                        state.export(judge, state.load(judge))
                    self.send_json({"ok": True, "out_dir": str(state.out_dir / judge)})
                else:
                    self.send(404, b"not found", "text/plain")
            except (ValueError, KeyError) as error:
                self.send_json({"error": str(error)}, 400)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sheets", type=Path, default=ROOT / "artifacts" / "judging")
    parser.add_argument("--out", type=Path, default=None,
                        help="where judgments go (default: <sheets>/human)")
    parser.add_argument("--priority", type=Path, default=ROOT / "docs" / "review" / "20261201" / "priority.csv",
                        help="answers to judge first: a CSV of tier, sheet, row id "
                             "(or a text file of sheet names)")
    parser.add_argument("--only", type=Path,
                        default=ROOT / "docs" / "review" / "20261201" / "gemma_rows.csv",
                        help="judge only these rows: a CSV of sheet, row id (default: the "
                             "Gemma answers list, if it exists)")
    parser.add_argument("--no-hints", action="store_true",
                        help="never send the AI first pass to the page")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    state = State(args.sheets, args.out or args.sheets / "human", args.priority, args.only)
    state.no_hints = args.no_hints
    sheets, groups = state.view()
    limit = f" (only the rows listed in {args.only})" if state.allowed() is not None else ""
    print(f"{len(sheets)} sheets, {len(groups)} distinct answers to judge{limit}, from {args.sheets}")
    print(f"Judgments save to {state.out_dir}/<JUDGE>/")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    url = f"http://localhost:{args.port}"
    print(f"Open {url}   (Ctrl+C to stop; your work is already saved)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
