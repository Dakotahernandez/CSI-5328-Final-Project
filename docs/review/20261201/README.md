# Review packet, 2026-12-01

All answers will now be judged by people. AI judging has been dropped, and nothing here
uses AI verdicts.

## Files

| File | What it is | Who | Time |
|---|---|---|---|
| `questions_to_approve.csv` | The 64 new questions in `data/eval/questions_extra.jsonl`: 50 answerable and 14 unanswerable (8 `after_corpus`, 3 `not_covered`, 3 `false_premise`). | Both authors, separately, then agree. | About 1 to 1.5 hours each. |
| `priority.csv` (+ `priority.key.json`) | Answers to judge first: tier 1 is every judged count on the slides (567 answers), tier 2 the headline new runs (176). Flagged answers come first. No run labels; the key file has them. | Whoever judges. | Tier 1 takes 9.5–19 hours, tier 2 takes 3–6 hours. |
| `judging_sheets.md` | Every blind sheet to judge, with its path, row count and distinct-answer count. That's 7 new sheets (849 answers) and the 10 original sheets the report's numbers come from (902 answers). | Split the sheets between the two authors. | At 1 to 2 minutes per answer: 14 to 28 hours for the new sheets and 15 to 30 hours for the originals. |

## questions_to_approve.csv

Each row has the id, the type (answerable, or unanswerable with its category), the
question, why it is unanswerable (where that applies), and the source case. For each
question, put an `x` in `approve`, `edit` or `reject`, and use `comment` for the reason
or the new wording.

The question file records only the source **case**. It doesn't record the passage the
question was drafted from, and it has no reference answers. So `reference_answer` says
"(none recorded)". `source_passage_text` is filled in only for the 23 questions whose
case has a single passage, where that passage must be the source. For the others, the
column says how many passages the case has. Judge each question against its case.

Once a question is approved, delete "NOT yet approved by the team" from its
`provenance` in `data/eval/questions_extra.jsonl`. The same 14 unanswerable questions
also appear in `data/eval/questions_extra_unanswerable.jsonl`.

## Judge first

Start with `priority.csv` in the judging page. Tier 1 (567 answers, 9.5–19 hours) covers every judged number on the slides. Tier 2 (176 answers, 3–6 hours) covers the headline new runs. An AI screening pass flagged likely errors so they come first. It decides no verdict.

## Judging

See `judging_sheets.md`. Follow `docs/judging.md`. Before anyone starts, decide who
judges which sheets. After a sheet is finished, score it with
`.venv/bin/unnamed eval score-judgments SHEET.csv`, which reads the `.key.json` next to
it. Score each sheet in its own run: the same setup label on two sheets would overwrite
itself in one run.
