# Held-out test: Qwen3-235B-A22B as the generator (2026-12-07)

A second size check after the Llama 3.3 70B run (`heldout_results_70b.md`). The setup is unchanged: the same 66
held-out questions (51 answerable, 15 unanswerable), the same 2026 corpus, the same BGE retriever and the same full
checks. Only the generator changed, to Qwen3-235B-A22B-Instruct-2507. It is a mixture-of-experts model with 235B
total parameters and 22B active per token, served as 4-bit AWQ (`QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ`,
124 GB) on one H200. There was no fine-tuning.

Runs: `artifacts/models/pod-qwen235b-20261207/`, `20261207T155623Z` (focused2 prompt) and `20261207T160019Z`
(default prompt). Grades are an AI first pass in `artifacts/judging/iter2_ai_grades.json` (arms
`heldout-qwen235b-focused2` and `heldout-qwen235b-default`). They use the same rules (docs/judging.md) and cause
codes as the earlier arms, and are **AI-screened, not hand-judged**. 96 new answers were graded. One more (x011,
focused2) matched an answer that was already graded word for word, so it reuses that grade.

"Handled" means an answerable question answered correctly, or an unanswerable one either declined or answered
correctly from a newer passage. A blocked answer counts as declined.

| run | correct (answerable) | declined (answerable) | handled | wrong claims (partial + wrong) |
|---|---|---|---|---|
| v4 default (Dec 4) | 38 | 5 | 52/66 | 9 |
| v4 focused2 (Dec 4) | 37 | 8 | 52/66 | 6 |
| base default (Dec 4) | 34 | 8 | 48/66 | 10 |
| base focused2 (Dec 4) | 38 | 7 | 53/66 | 6 |
| 70B focused2 (Dec 7) | 43 | 2 | 57/66 | 7 (5 + 2) |
| 70B default (Dec 7) | 35 | 8 | 49/66 | 9 (7 + 2) |
| **235B focused2** | 41 | 5 | **56/66** | **5 (4 + 1)** |
| **235B default** | 32 | 8 | 46/66 | 12 (10 + 2) |

**Declined answerable questions.** The focused2 arm refused 5 answerable questions (q002, q004, q032, q037, x045)
and none were blocked. The default arm refused none, but the citation check blocked 8 (q004, q007, q009, x007, x010,
x011, x012, x016). Every one of those 8 was answered correctly by the focused2 arm.

**Unanswerable questions.** Both arms declined all 11 out-of-scope questions and answered the 4 newer-law questions
(v003, v004, v005, v007). focused2 is the first arm in any run to get all four right: on v007 it states the Grants Pass
holding. The default arm is partial on v007.

McNemar exact test on "handled" (questions only the 235B arm handled, against questions only the other arm handled;
two-sided p):

| comparison | 235B only | other only | p |
|---|---|---|---|
| 235B focused2 vs base focused2 (53/66) | 6 | 3 | 0.51 |
| 235B focused2 vs v4 focused2 (52/66) | 8 | 4 | 0.39 |
| 235B focused2 vs 70B focused2 (57/66) | 3 | 4 | 1.00 |
| 235B default vs base focused2 | 5 | 12 | 0.14 |
| 235B default vs v4 focused2 | 7 | 13 | 0.26 |
| 235B default vs 70B default (49/66) | 4 | 7 | 0.55 |
| 235B focused2 vs 235B default | 12 | 2 | 0.01 |

## Reading

Qwen3-235B with focused2 ties 70B focused2 (56 and 57 of 66; the two arms differ on only 7 questions). Neither is
significantly better than Gemma with the same prompt. 235B makes the fewest wrong claims of any arm: 5, against 6 for
Gemma focused2 and 7 for 70B focused2. It also declines more often than 70B (5 answerable questions against 2). A
model about 3× larger in total parameters than 70B, with fewer active parameters per token, did not raise the number
of questions handled. The prompt matters more again: within 235B, focused2 beats default by 12 questions to 2
(p = 0.01). This is the same pattern as 70B (p = 0.02).

The default prompt hurts 235B in two ways. Longer answers (183 tokens against 100) trip the citation check on 8
answerable questions. They also add more claims cited to passages that don't say them (cause D: q001, q013, q022,
x019, x030).

The 235B arms still show the same kinds of failure:
- **Off-question passages used as if on point** (cause A): Flowers Foods' FAA text treated as Commerce Clause power
  on q025, and the Lewis executive-action test on x047.
- **Law that has changed** (cause E): Chevron deference on q037 (default), and Belton without Gant on q002 (default).
- **Unsupported but correct statements of law** (cause D): the Erie rule on q026 is stated in both arms, but the only
  source either arm cites is Berk v. Choy, which says nothing about it.

Rule 2 (a claim is supported only if a passage it cites says it) decided 2 of focused2's 5 wrong claims and 5 of
default's 12. In those cases the law stated is right but the cited passage doesn't say it. The earlier arms were
graded the same way.

Examples:

- **v007, punishing homeless people for sleeping outside (Grants Pass).** Gemma focused2 declined. 70B focused2
  hedged (partial) and 70B default stated the overruled Martin rule (wrong). 235B focused2 states the holding: camping
  bans regulate conduct, not status [900000333_65], and the Court rejected the "involuntarily homeless" line
  [900000333_77], so cities may enforce them (correct). 235B default gets the holding right but then says enforcement
  "may be limited" for the involuntarily homeless, which is the rule Grants Pass rejected (partial, B).
- **q037, deference to agency readings of statutes.** 235B focused2 declined. 235B default says courts may defer to
  reasonable agency readings of ambiguous statutes. It cites Loper Bright's description of Chevron step two
  [900000335_29] and Kisor's rule for regulations [900000005_53], although Loper Bright overruled Chevron (wrong, E).
  Every model that answered this question made the same error.

## Speed

These figures come from `summary.json` (vLLM server metrics, one request at a time, vLLM 0.34.0, AWQ weights with bf16
activations, fp8 KV cache):

| arm | server s/answer | tokens per answer | decode tokens/min, single stream | wall time (66 questions) |
|---|---|---|---|---|
| 235B focused2 | 1.44 | 100 | 4,981 | 167 s |
| 235B default | 2.38 | 183 | 5,105 | 235 s |
| 70B focused2 (Dec 7) | 2.46 | 109 | 2,912 | 227 s |

The client-side run records show 2.15 and 3.16 s/answer, including retrieval and checks. Decoding on the 235B model
is about 1.7× faster than on 70B, because each token runs only 22B active parameters at 4 bits. It is about 2.6×
faster than Gemma on the Mac (about 1,900 tokens/min).

## Cost

Balance was $9.72 before and $4.74 after (RunPod get-balance at 16:06Z; it read $4.90 at 16:01Z, so $0.16 more was billed after the delete), so the total spend was **$4.98** over three pods.
Spend per pod comes from balance reads taken between attempts.

| pod | GPU, price | what happened | spend |
|---|---|---|---|
| lqy8upbl0b5oc6 | H200 SXM, Community, $3.59/hr | `vllm-openai:v0.32.0-cu129`: vLLM crashed at import (torchcodec library would not load) | $0.69 |
| l7knkgoicpz0a3 | H200 SXM, Community, $3.59/hr | Same image with torchcodec removed: the host reported its GPU "busy or unavailable" | $0.26 |
| pwmq1teqg0u2rp | H200 SXM, Secure EUR-IS-4, $5.29/hr | `vllm-openai:v0.34.0`: loaded the model in 3 min, then crash-looped for about 28 min. The AWQ model ran in fp16, but the FA3 kernel with fp8 KV cache needs bf16. Fixed with `--dtype bfloat16` (pod updated in place); serving at 15:53Z, both arms done at 16:00Z | $4.03 |

Only about 7 of the 63 pod-minutes were spent on the two runs themselves. The failed attempts cost about $3.30.

Lessons for any later run:
- Use the v0.34 image on a CUDA ≥ 13 host.
- Pass `--dtype bfloat16` with AWQ and `--kv-cache-dtype fp8`.
- A crash loop resets the pod's self-stop timer, because the container restarts. Watch the logs for the first
  minutes instead of only the driver's ready probe.

All three pods were terminated through the RunPod MCP, and list-pods returned none afterwards.
