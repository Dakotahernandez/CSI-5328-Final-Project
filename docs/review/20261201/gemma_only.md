# Human judging: Gemma answers only

`priority.csv` now lists only answers written by **Gemma 4 E4B**: base Gemma
(`google/gemma-4-E4B-it`, no adapter) and its adapters `generator_v3` and
`generator_v4`. The generator for each run label comes from its `eval generation` run
record (`generator.model` / `generator.adapter`, or `config.generation` in the older
runs). No run label was unclear. An answer is included if any of its rows comes from a
Gemma E4B run, even when the same answer also appears under a non-Gemma run. The
previous full list is kept as `priority_all.csv` (with `priority_all.key.json`).

## Counts (distinct answers)

| Tier | What | Answers | Major / minor / none flags | Time at 1–2 min each |
|---|---|---|---|---|
| 1 | Gemma answers behind slide numbers | 179 | 28 / 35 / 116 | 3–6 hours |
| 2 | Headline new Gemma runs | 158 | 10 / 25 / 123 | 2.6–5.3 hours |
| 3 | Every other Gemma answer | 399 | 48 / 51 / 300 | 6.7–13.3 hours |
| **Total** | | **736** | **86 / 111 / 539** | **12.3–24.5 hours** |

Within each tier, answers the AI screening pass flagged come first (major, then minor,
then none). The flags are hints only and decide no verdict. `priority.key.json` maps each
row to its run labels.

## Included run labels (Gemma 4 E4B)

**Tier 1:**
- base-bm25 alone and full
- base-trained full
- v3-trained full
- v4-trained full
- nearmiss-base-trained and nearmiss-v3-trained, full and rag
- indomain-base-trained and indomain-v3-trained, full and rag

**Tier 2:**
- extra-base-bge full and extra-v4-bge full, including their -unans runs
- c2026-extra-base-bge full
- c2026-test-base-bge full

**Tier 3:** every other E4B arm:
- base-bm25 rag, base-trained rag, base-bge, v3-trained rag, v3-bm25
- v4-trained rag, v4-bm25, v4-bge
- dev-base-trained and dev-v4-trained
- nearmiss-v4-trained, indomain-v4-trained
- extra-base-bm25, extra-base-trained, extra-v3-trained and extra-v4-trained, each with its -unans runs where they exist
- extra-nearmiss-base-trained, extra-nearmiss-v4-trained
- the c2026 rag arms, and c2026-indomain-base-bge

## Excluded, and why

- **Qwen3 0.6B / 1.7B / 4B and SmolLM2-360M:** not Gemma. This covers the students, the
  round-2 variants (A/B/C), the qwen4b runs and every `small-qwen1.7b-*` run on the new
  sheets.
- **Gemma 4 E2B** (`e2b-base`, `e2b-trained`, and their nearmiss and indomain arms,
  92 answers): a different, smaller Gemma model trained as a student, not the E4B
  generator. Left out per "Gemma 4 E4B"; add them back if Dakota wants every Gemma
  model.

## Slide numbers that keep only the AI judgments

- The student table (slide 14). Its teacher row is base Gemma E4B and stays in tier 1.
  These rows are excluded:
  - E2B: 19 → 19
  - Qwen3 1.7B: 12 → 22
  - Qwen3 4B: 16 → 20
  - Qwen3 0.6B: 0 → 12
  - SmolLM2: 0 → 5
  - the wrong-claim percentages beside them
- Round 2: Qwen3 1.7B at 20 / 18 / 17 and Qwen3 0.6B at 16 / 12 / 11.
- The on-topic-distractor result: 14 vs. 11 correct.
- Anything in the notes that rests on those, such as "half the size, close behind" and
  "22 to 25".

The Gemma comparisons stay fully covered by human judging:
- 9 / 17 / 25 / 13 / 25
- near-miss 18 of 23 and 7 of 19
- the in-domain overruled-law count
- v3's 46% → 25% with the trained check
