# Sheets to judge by hand

People judge every answer. The AI pass is only a screening step: it flags likely errors so
they can be looked at first. It does not decide any verdict, and no number in the report
comes from it.

Judge with the page in `tools/judge_ui/` (`python3 tools/judge_ui/serve.py`, then open
http://127.0.0.1:8765). Its verdicts are saved under `artifacts/judging/human/<JUDGE>/`.
The command-line alternative is `.venv/bin/unnamed eval judge SHEET.csv --judge INITIALS`.
Both show each distinct answer once, so the work is the distinct count. Rules:
`docs/judging.md`.

## Judge first

`priority.csv` lists the answers to judge first, one row per distinct answer (tier,
sheet, item). Within each tier, answers the AI pass flagged come first. It has no run
labels; `priority.key.json` maps each row to its labels.

| Tier | What | Distinct answers | Time at 1–2 min each |
|---|---|---|---|
| 1 | Every judged count on the slides (the 9 / 17 / 25 / 13 / 25 bars, near-miss 18 of 23 and 7 of 19, the in-domain "overruled law" count, the student table, round 2's 20/18/17 and 16/12/11, the 14 vs. 11 distractor result, v3's 46% → 25%) | 567 | 9.5–19 hours |
| 2 | Headline new runs: extra-base-bge and extra-v4-bge (full, answerable plus -unans), c2026-extra-base-bge and c2026-test-base-bge (full) | 176 | 3–6 hours |

Tier 1 labels: base-bm25/alone, base-bm25/full, base-trained/full, v3-trained/full,
v4-trained/full, nearmiss-base-trained/full and /rag, nearmiss-v3-trained/full and /rag,
indomain-base-trained/full and /rag, indomain-v3-trained/full and /rag, e2b-base/full,
e2b-trained/full, qwen1.7b-base/full, qwen1.7b-trained/full, qwen4b-base/full,
qwen4b-trained/full, qwen0.6b-trained/full, smol360m-base/full, smol360m-trained/full,
qwen1.7b-A/B/C/full, qwen0.6b-A/B/C/full, nearmiss-qwen1.7b-B/full,
nearmiss-qwen1.7b-trained/full. The page lists 714 entries, not 743, because some answers
appear in both tiers or on more than one sheet.

## New sheets (written 2026-11-30)

The AI screening flags for each sheet are in `artifacts/judging/<sheet>-aiflags.csv`
(columns item, ai_verdict, flag, reason). A flag is major, minor or none.

| Sheet | Rows | Distinct | Major / minor flags | Run labels (rows) |
|---|---|---|---|---|
| `extra-A-20261130-2057.csv` | 367 | 319 | 35 / 49 | extra-base-bge 46, extra-base-trained full 48 + rag 48, extra-base-bm25 46, base-bge 25, small-qwen1.7b-trained-bge 25, -trained-bge-extra 46, -trained-extra 47, -untrained-extra 36 |
| `extra-B-20261130-2046.csv` | 206 | 160 | 14 / 19 | extra-v4-bge 46, extra-v4-trained full 46 + rag 47, extra-v3-trained 41, v4-bge 26 |
| `extra-C-20261130-2038.csv` | 84 | 74 | 8 / 4 | extra-nearmiss-base-trained 44, extra-nearmiss-v4-trained 40 |
| `extra-small-20261130-2028.csv` | 154 | 154 | 25 / 24 | small-qwen1.7b-trained-bge 25, -trained-bge-extra 46, -trained-extra 47, -untrained-extra 36 |
| `extra-unans-A-20261130-2111.csv` | 37 | 31 | 12 / 3 | extra-base-bge-unans 6, extra-base-trained-unans full 6 + rag 6, extra-base-bm25-unans 4, small-qwen1.7b-* -unans 15 |
| `extra-unans-B-20261130-2054.csv` | 18 | 13 | 5 / 0 | extra-v4-bge-unans 5, extra-v4-trained-unans full 5 + rag 5, extra-v3-trained-unans 3 |
| `c2026-20261130-2221.csv` | 179 | 98 | 7 / 20 | c2026-extra-base-bge full 49 + rag 58, c2026-test-base-bge full 24 + rag 27, c2026-indomain-base-bge full 8 + rag 13 |
| **Total** | **1,045** | **849** | **106 / 119** | |

Every arm is `/full` unless a rag count is listed. On the unans sheets, outdated law
stated as current on an unanswerable question is flagged major.

**c2026 sheet.** The 8 `after_corpus` questions (v001–v008 in
`data/eval/questions_extra.jsonl`) may now be answerable from the 2018–2026 passages.
They make up 13 rows (7 distinct answers) on this sheet. Judge them like any other row:
`correct` if the cited newer passage supports the answer, with
`answerable in 2026 corpus` in `note`.

## Original sheets behind the report's numbers

These come from the `eval score-judgments` runs that `scripts/report_tables.py` turns
into `docs/report/results.md` (§4 of the report and the slides). **The AI first pass is in
the sheet's own `judgment` and `note` columns, on rows whose `judge` is `Claude (AI)`.**
The judging page reads those columns as hints: wrong counts as a major flag and partial
as a minor one.

| Sheet | Rows | Distinct | Run labels (rows) |
|---|---|---|---|
| `sheet-20261108-2250.csv` | 202 | 129 | base-bm25 alone 34 / full 23 / rag 24; base-trained full 26 / rag 26; v3-bm25 full 21; v3-trained full 24 / rag 24 |
| `hard-20261110-0019.csv` | 101 | 52 | nearmiss-base-trained full 23 / rag 23; nearmiss-v3-trained full 19 / rag 21; indomain-base-trained full 5 / rag 6; indomain-v3-trained full 2 / rag 2 |
| `v4-20261111.csv` | 190 | 104 | v4-trained full 26 / rag 26; v4-bm25 full 22; nearmiss-v4-trained full 22 / rag 22; dev-base-trained and dev-v4-trained full + rag 66; indomain-v4-trained 6 |
| `small-20261119-0041.csv` | 54 | 54 | smol360m-trained 24, -base 1, nearmiss 20, indomain 9 |
| `small-20261119-0045.csv` | 56 | 56 | qwen0.6b-trained 23, nearmiss 21, indomain-trained 11, indomain-base 1 |
| `small-20261119-0051.csv` | 101 | 101 | qwen1.7b-base 21, -trained 26, nearmiss base 18 / trained 24, indomain 6 + 6 |
| `small-20261119-0141.csv` | 92 | 91 | e2b-base 24, -trained 23, nearmiss 21 + 19, indomain 4 + 1 |
| `round2-judge-teacher.csv` | 77 | 77 | qwen1.7b-B 24, -C 23, nearmiss-qwen1.7b-B 23, indomain-qwen1.7b-B 7 |
| `round2-judge-a.csv` | 133 | 130 | qwen0.6b-A 23, -B 25, -C 27, qwen1.7b-A 25, nearmiss-qwen0.6b-C 23, indomain-qwen0.6b-C 10 |
| `qwen4b-judge.csv` | 108 | 108 | qwen4b-base 25, -trained 25, nearmiss 22 + 21, indomain 11 + 4 |
| **Total** | **1,114** | **902** | |

These sheets back the slides' comparisons. "17 to 25 correct" is base-bm25/full against
base-trained/full, and "13 vs. 25" is v3-trained/full against v4-trained/full; both are on
`sheet-20261108-2250` and `v4-20261111`.

Not listed: `round2-a-20261119-2229.csv`, `round2-teacher-20261119-2218.csv` and
`small-20261120-0351.csv`. They are the full pod sheets that `scripts/scope_sheet.py` cut
the scored sheets from.
