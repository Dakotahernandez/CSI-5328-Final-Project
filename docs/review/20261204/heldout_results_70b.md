# Held-out test: Llama 3.3 70B as the generator (2026-12-07)

A size check, not a tuning step: the same 66 held-out questions (51 answerable, 15 unanswerable),
the same 2026 corpus, BGE retriever and full checks as the Dec 4 runs, with only the generator
swapped for Llama 3.3 70B Instruct (FP8, `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`) served
on one H200. No fine-tuning. Runs: `artifacts/models/pod-bigmodel-20261207/`
`20261207T015440Z` (focused2 prompt) and `20261207T015923Z` (default prompt). Grades: AI first
pass in `artifacts/judging/iter2_ai_grades.json` (arms `heldout-llama70b-focused2`,
`heldout-llama70b-default`), same rules (docs/judging.md) and cause codes as the earlier arms,
**AI-screened, not hand-judged**. 99 new answers graded; one (x042, focused2) was identical to an
answer already graded and reuses that grade. "Handled" = answerable and correct, or unanswerable
and either declined or answered correctly from a newer passage. A blocked answer counts as declined.

| run | correct (answerable) | partial or wrong | declined (answerable) | handled | wrong claims (partial + wrong) |
|---|---|---|---|---|---|
| v4 default (Dec 4) | 38 | 9 | 5 | 52/66 | 9 |
| v4 focused2 (Dec 4) | 37 | 6 | 8 | 52/66 | 6 |
| base default (Dec 4) | 34 | 10 | 8 | 48/66 | 10 |
| base focused2 (Dec 4) | 38 | 6 | 7 | 53/66 | 6 |
| **70B focused2** | 43 | 7 | 2 | **57/66** | 7 (5 + 2) |
| **70B default** | 35 | 9 | 8 | 49/66 | 9 (7 + 2) |

Unanswerable questions: both 70B arms declined 11 of 15 and answered the other 4 (v003, v004,
v005, v007). Three of those are correct from 2023–2024 passages; v007 (Grants Pass) is partial in
focused2 and wrong in default. The default arm's 8 "declined" answerable questions include 4 the
citation check blocked (q004, q017, x019, x046); focused2 had 1 blocked (x005).

McNemar exact test on "handled" (questions only the 70B arm handled / only the other handled,
two-sided p):

| comparison | 70B only | other only | p |
|---|---|---|---|
| 70B focused2 vs base focused2 (53/66) | 7 | 3 | 0.34 |
| 70B focused2 vs v4 focused2 (52/66) | 8 | 3 | 0.23 |
| 70B default vs base focused2 (53/66) | 4 | 8 | 0.39 |
| 70B default vs v4 focused2 (52/66) | 6 | 9 | 0.61 |
| 70B focused2 vs 70B default | 9 | 1 | 0.02 |

## Reading

70B with focused2 is the best held-out arm so far (57/66), but the gain over Gemma with the same
prompt (+4 and +5 questions) is not significant. It mostly comes from answering more: it declined
2 answerable questions where Gemma declined 7–8, and the extra answers were mostly right. Wrong
claims did not drop (7 against 6). The prompt matters more than model size here: 70B with the
default prompt (49/66) is no better than Gemma, and focused2 beats default within 70B (p = 0.02).

The same failure types remain: off-question passages used as if on point (cause A: Flowers Foods
FAA text as Commerce Clause power on q025, the tort outrageousness test on x047) and law that has
changed (cause E: Chevron deference on q037 in both arms, Belton without Gant on q002).

Examples where 70B differs from Gemma:

- **q009, race-based jury strikes.** Base and v4 focused2 both stated the rejected pre-Batson view
  that a prosecutor may strike jurors for race, citing the passage in Flowers that describes it
  (wrong). 70B focused2 says a prosecutor cannot, with Flowers's Batson passage [900000011_43]
  (correct). It still cites the pre-Batson passage on its first sentence.
- **x045, a federal highway through a public park.** Every Gemma arm declined. Both 70B arms
  answered from the DOT Act §4(f) text in Overton Park [11712629_13]: only if there is no feasible
  and prudent alternative and the project minimizes harm (correct).
- **v007, punishing homeless people for sleeping outside (Grants Pass).** Gemma focused2 declined.
  70B default says involuntarily homeless people may not be punished, citing passages where
  Grants Pass describes the Ninth Circuit's Martin rule in order to reject it (wrong). 70B
  focused2 hedges and is partial. Likewise on q037 (agency deference), Gemma focused2 declined
  and both 70B arms state Chevron-style deference, which Loper Bright overruled (wrong).

## Speed

From `summary.json` (vLLM server metrics, one request at a time):

| arm | server s/answer | tokens per answer | decode tokens/min, single stream | wall time (66 questions) |
|---|---|---|---|---|
| 70B focused2 | 2.46 | 109 | 2,912 | 227 s |
| 70B default | 3.28 | 149 | 2,908 | 283 s |

The client-side run records show 3.08 and 3.95 s/answer, including retrieval and checks. For
comparison: Gemma on the Mac decodes about 1,900 tokens/min, and Gemma batched on an A40 took
7.8 s/answer. The 70B model on an H200 is about 1.5× faster per token than Gemma on the Mac,
on hardware that costs $5.29 an hour.

## Cost

One H200 SXM (Secure Cloud, $5.29/hr), 0.665 pod-hours, about 40 minutes. Actual spend $3.44
(balance $13.25 before, $9.81 after; estimate was $3.52). About 30 of the 40 minutes were lost to
two driver-script bugs: the RunPod proxy refused Python's default urllib User-Agent (403),
and then the eval CLI arguments were in the wrong order. The two runs themselves took under 10
minutes.
