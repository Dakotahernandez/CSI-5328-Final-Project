"""Make a blind judging sheet that holds only the setups a plan says to judge.

`eval judging-sheet` puts every non-dev run on the sheet. Round 2's plan judges fewer
(docs/training-log.md, "Round 2 plan"), so this keeps the rows of the named setups and
writes a new sheet and key. It reads the key itself and prints only counts, so the judge
never sees which setup wrote a row. Answers word for word the same, with the same
sources, as an answer already judged on another sheet get that label, noted as reused.

    python scripts/scope_sheet.py SHEET OUT SETUP [SETUP ...]
"""

import json
import sys
from pathlib import Path

from unnamed.eval.judging import group_rows, read_sheet, write_sheet

sheet, out, scope = Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:])
key = json.loads(sheet.with_suffix(".key.json").read_text(encoding="utf-8"))
rows = [row for row in read_sheet(sheet) if key[row["item"]]["arm"] in scope]
judged = {}
for other in sorted(Path("artifacts/judging").glob("*.csv")):
    if other in (sheet, out):
        continue
    for group in group_rows(read_sheet(other)):
        if group.judged:
            first = group.rows[0]
            judged[(group.question, group.answer, group.sources)] = first
reused = 0
for group in group_rows(rows):
    found = judged.get((group.question, group.answer, group.sources))
    if found:
        reused += 1
        for row in group.rows:
            row.update(judgment=found["judgment"], judge=found["judge"],
                       note=("reused from an earlier sheet; " + found["note"]).rstrip("; "))
write_sheet(out, rows)
out.with_suffix(".key.json").write_text(
    json.dumps({row["item"]: key[row["item"]] for row in rows}, indent=1), encoding="utf-8"
)
groups = group_rows(rows)
print(f"{out}: {len(rows)} rows, {len(groups)} distinct answers, {reused} reused, "
      f"{sum(not g.judged for g in groups)} to judge")
