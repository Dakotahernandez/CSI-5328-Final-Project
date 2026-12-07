# Held-out test: default prompt vs. "focused2" (2026-12-04)

**These grades are AI-screened (Claude, first pass), not hand-judged.** They follow
docs/judging.md and the same rules as the dev grades. A human check is still owed.

## What was tested

- The fix: the "focused2" answering prompt (src/unnamed/rag/prompts.py), chosen on the dev
  questions before any held-out answer was graded (docs/review/20261203/dev_winner.md).
- Held-out set: 66 questions never used for tuning (data/eval/questions_iter_heldout.jsonl,
  split in data/eval/split_iter_20261201.json): the 34 original test questions plus 32 of the
  64 extra questions. 51 are answerable from the 2026 corpus and 15 are not.
- 2026 corpus, BGE retriever, full checks on, the same settings for every arm.
- Run records (copied from the pod as each arm finished):
  artifacts/models/pod-heldout-20261204/runs/ — 20261204T162228Z (v4 default),
  T163223Z (v4 focused2), T164654Z (base default), T165628Z (base focused2).
- Grades: artifacts/judging/iter2_ai_grades.json (165 distinct answers; 93 identical to
  answers already graded on Dec 1 reuse that grade).

## Results

| Arm | Correct (of 51 answerable) | Partial or wrong (all 66) | Declined: answerable / unanswerable | Handled correctly (of 66) |
|---|---|---|---|---|
| v4, default prompt   | 38 | 9 | 5 / 11 | 52 |
| v4, focused2         | 37 | 6 | 8 / 12 | 52 |
| base, default prompt | 34 | 10 | 8 / 10 | 48 |
| base, focused2       | 38 | 6 | 7 / 12 | 53 |

"Handled correctly" = answerable and graded correct, or unanswerable and either declined or
answered correctly from a newer passage.

Paired exact McNemar test on handled-correctly per question:

| Comparison | Improved | Worse | p |
|---|---|---|---|
| v4 default → v4 focused2 | 6 | 6 | 1.00 |
| base default → base focused2 | 8 | 3 | 0.23 |

## Reading

- focused2 cuts answers with a wrong claim by a third for both models (v4 9 → 6, base 10 → 6),
  and declines a little more often on unanswerable questions (v4 11 → 12, base 10 → 12).
- For v4 the fewer errors are paid for with more declines on answerable questions (5 → 8);
  questions handled correctly stay at 52. For base Gemma, correct answers rise 34 → 38.
- Neither change is statistically significant on 66 questions. This is a consistent
  direction (fewer wrong claims, more caution), not a proven gain.

## Remaining partial or wrong answers (focused2, both models)

Causes, using the codes from step 1 (A off-question passage, B non-holding stated as law,
C doesn't answer, D beyond the passage, E outdated):

| Arm | A | B | C | D | E |
|---|---|---|---|---|---|
| v4 default   | 2 | 1 | 2 | 2 | 2 |
| v4 focused2  | 2 | 1 | 2 | 0 | 1 |
| base default | 4 | 2 | 3 | 0 | 1 |
| base focused2| 2 | 1 | 2 | 0 | 1 |

The remaining ones are mostly the same few questions every arm misses: an off-topic passage
added to an otherwise right answer (Lewis/IIED standard for outrageous conduct; Flowers Foods
for intrastate commerce), the rejected pre-Batson rule stated as law, Berk v. Choy never
saying whether state law applies, and Belton without Gant.
