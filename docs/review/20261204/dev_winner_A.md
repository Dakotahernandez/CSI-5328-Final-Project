# Phase A dev winner (written 2026-12-05, before any Phase A held-out answer was run or graded)

All four Phase A arms use the "focused2" prompt. Run on the 55 dev questions and the 16 in-domain
questions, for v4 and for base Gemma. Run files: `artifacts/models/pod-phaseA-20261205/runs/`
(20261205T171650Z … 20261205T185655Z). Grades: AI first pass (Claude), in
`artifacts/judging/iter2_ai_grades.json`; **AI-screened, not hand-judged**.

| arm | what it does |
|---|---|
| gate | BGE reranker v2-m3 drops passages scoring below 0.10 |
| check | a second generator pass checks the draft against its cited passages (`generation.verify`) |
| both | gate + check |
| rerank | retrieve 20, rerank with BGE reranker v2-m3, keep the best 10 (no threshold) |

## Dev (55 questions: 44 answerable, 11 unanswerable)

"handled" = answerable and graded correct, or unanswerable and declined.

| model | arm | correct (answerable) | partial or wrong (all) | declined (answerable) | handled |
|---|---|---|---|---|---|
| v4 | gate | 29 | 3 | 11 | 41/55 |
| v4 | check | 13 | 5 | 25 | 25/55 |
| v4 | both | 20 | 4 | 18 | 33/55 |
| v4 | **rerank** | **34** | 4 | **5** | **46/55** |
| base | gate | 29 | 3 | 11 | 41/55 |
| base | check | 23 | 3 | 17 | 35/55 |
| base | both | 22 | 4 | 16 | 35/55 |
| base | **rerank** | **33** | 3 | **7** | **45/55** |

For reference, focused2 alone on dev (iteration 2): v4 26 correct / 6 partial or wrong;
base 26 / 6. Default prompt: 25 / 9 for both.

## In-domain (16 questions)

handled: v4 gate 14, check 13, both 13, rerank 14; base gate 13, check 13, both 12, rerank 14.
No arm is clearly better here; rerank ties for best on both models.

## Winner: **rerank** (retrieve 20, rerank, keep 10), for both models

It has the most correct answers and the fewest answerable questions declined, with no more
partial or wrong answers than the others. The gate and self-check arms mostly trade correct
answers for refusals. Held-out (66 questions) is run for `heldout-v4-rerank` and
`heldout-base-rerank` only, and compared by McNemar exact test with the Dec 4 held-out runs
(v4/base default and focused2, `artifacts/models/pod-heldout-20261204/runs/`).

## Changes made during Phase A (recorded here as agreed)

1. **Gate cutoff rule, 90% → 85%, dev only.** The first rule (highest threshold keeping a
   relevant passage for at least 90% as many answerable dev questions as no threshold) picked
   0.0, i.e. no gate. I stopped Phase A before any answer was generated and changed it to 85%,
   which gave 0.10. Only `artifacts/gate_tuning.json` (dev retrieval) was looked at.
2. **Held-out cut to the dev winner.** The script would have run held-out for all 8 arms; on
   2026-12-05 at 12:57 PM Central it was stopped as soon as dev and in-domain finished
   (`logs/phaseA_cut.log`), before any held-out arm produced an answer, and only the winner's
   held-out runs are made. This saves about 2 hours of pod time.
