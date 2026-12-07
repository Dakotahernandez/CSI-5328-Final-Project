# Phase B dev winner, v5 vs v6 (written 2026-12-05, before any v5 or v6 held-out answer was graded)

Both models are LoRA adapters on Gemma 4 E4B, trained the v4 way (distilled answers kept only when
their sources support them) with the "focused2" prompt and 10 sources per training prompt.

| model | teacher | training examples kept | of 2,374 prompts |
|---|---|---|---|
| v5 | base Gemma 4 E4B | 805 (644 answers + 161 refusals) | 34% |
| v6 | Qwen2.5-32B-Instruct, 4-bit | 271 (217 answers + 54 refusals) | 11% |

The Qwen teacher refused 1,580 of the 2,374 training prompts under the focused2 prompt, so v6 trained
on a third as many examples as v5.

Runs: v5 `artifacts/models/pod-phaseA-20261205/runs/20261205T203514Z` (dev), `…T203747Z` (in-domain);
v6 `artifacts/models/pod-v6-20261205/runs/20261205T202058Z` (dev), `…T202311Z` (in-domain).
Grades: AI first pass, `artifacts/judging/iter2_ai_grades.json`; **AI-screened, not hand-judged**.

## Dev (55: 44 answerable, 11 unanswerable) and in-domain (16)

| model | correct (answerable) | partial or wrong | declined (answerable) | dev handled | in-domain handled |
|---|---|---|---|---|---|
| v4, focused2 (reference) | 26 | 6 | 10 | 39/55 | 15/16 |
| v5, focused2 | 27 | 5 | 11 | 39/55 | 12/16 |
| v6, focused2 | 27 | **2** | 14 | 39/55 | 14/16 |

## Winner: **v6**

Dev "handled" ties at 39/55 for all three. The tie-break is the goal of this work: fewest partial or
wrong answers. v6 has 2 (v5 5, v4 6), and it is also better than v5 on in-domain (14 vs 12). It
declines more answerable questions (14 vs 11). Held-out: `heldout-v6-focused2` is graded and
compared by McNemar with v4 default and v4 focused2 (Dec 4). v5's held-out run exists but is not
graded for this comparison.

## Held-out result (graded after the winner above was written)

Run: `artifacts/models/pod-v6-20261205/runs/20261205T202915Z` (`heldout-v6-focused2`), 66 questions.
AI-screened, not hand-judged.

| run | correct (answerable) | partial or wrong | declined (answerable) | handled |
|---|---|---|---|---|
| v4 default (Dec 4) | 38 | 9 | 5 | 52/66 |
| v4 focused2 (Dec 4) | 37 | 6 | 8 | 52/66 |
| base focused2 (Dec 4) | 38 | 6 | 7 | 53/66 |
| **v6 focused2** | 31 | 8 | 12 | 46/66 |

McNemar exact on "handled" (questions only v6 handled / only the other handled, p):
v6 vs v4 default 4 / 10, p = 0.18; v6 vs v4 focused2 4 / 10, p = 0.18; v6 vs base focused2 3 / 10,
p = 0.09.

v6 is **worse** on held-out, not better (not significant at 0.05). Its lower partial rate on dev
came mostly from declining more, and on held-out it declines 12 answerable questions and still has
8 partial or wrong. Trained on only 271 examples (the Qwen teacher refused most prompts), it learned
to refuse more without learning to answer better. Adapters: `generator_v6_adapter.tgz`
(pod-v6-20261205/runs) and `generator_v5_adapter.tgz` (pod-phaseA-20261205/runs). v5's held-out
run is kept but was not graded.
