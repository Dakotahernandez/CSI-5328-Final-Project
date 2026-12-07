# Phase A held-out result (2026-12-05)

The dev winner (rerank: retrieve 20, rerank with BGE reranker v2-m3, keep 10; "focused2" prompt),
chosen in `dev_winner_A.md` before these runs existed, on the 66 held-out questions (51 answerable,
15 unanswerable). Runs: `artifacts/models/pod-phaseA-20261205/runs/20261205T191045Z` (v4) and
`20261205T192150Z` (base). Grades: AI first pass in `artifacts/judging/iter2_ai_grades.json`,
**AI-screened, not hand-judged**. "Handled" = answerable and correct, or unanswerable and declined.

| run | correct (answerable) | partial or wrong | declined (answerable) | handled |
|---|---|---|---|---|
| v4 default (Dec 4) | 38 | 9 | 5 | 52/66 |
| v4 focused2 (Dec 4) | 37 | 6 | 8 | 52/66 |
| **v4 rerank** | 35 | 11 | 5 | 50/66 |
| base default (Dec 4) | 34 | 10 | 8 | 48/66 |
| base focused2 (Dec 4) | 38 | 6 | 7 | 53/66 |
| **base rerank** | 36 | 11 | 4 | 51/66 |

McNemar exact test on "handled", rerank vs the other arm (questions only rerank handled / only the
other handled, two-sided p):

| comparison | rerank only | other only | p |
|---|---|---|---|
| v4 rerank vs v4 default | 7 | 9 | 0.80 |
| v4 rerank vs v4 focused2 | 6 | 8 | 0.79 |
| base rerank vs base default | 10 | 7 | 0.63 |
| base rerank vs base focused2 | 7 | 9 | 0.80 |

## Reading

The dev gain (v4 46/55 vs about 37–40/55 before) did **not** carry to held-out. On held-out,
rerank answers slightly more questions but more of the extra answers are partial: 6 of its 11
partial-or-wrong answers are cause A (the answer leans on a reranked passage that is near the
topic but off the question, e.g. tort "outrageous conduct" for a due-process question, FAA
transportation-worker passages for a Commerce Clause question, Bagley materiality for harmless
error). None of the differences is significant. Phase A does not beat focused2 alone.
