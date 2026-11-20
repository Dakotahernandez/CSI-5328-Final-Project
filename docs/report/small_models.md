# Small models: how small can the answer model be and stay grounded?

A record of the small-student experiment. The plan was fixed before the run, in
`docs/training-log.md` ("Small students plan"); the script is `scripts/pod_small.sh`.
Times are Central. Run on 2026-11-18, 5:25–8:06 PM. All four pods are terminated.

## Headline, judged

All 302 distinct answers were judged on 2026-11-18 by the same AI judge and rules as the
earlier sheets (see "Judged correctness" below). Test questions, full system:

| Model | Correct, of 26 answerable: untrained → trained | Wrong-claim rate of answers shown: untrained → trained |
|---|---|---|
| Gemma 4 E4B (teacher) | 25 → v4: 25 | 4% → v4: 4% |
| Gemma 4 E2B | 19 → 19 | 17% → 17% |
| **Qwen3 1.7B** | **12 → 22** (p = 0.013) | **43% → 15%** |
| Qwen3 0.6B | 0 → 12 (p < 0.001) | – → 48% |
| SmolLM2-360M | 0 → 5 (p = 0.06) | – → 79% |

p is the exact McNemar test, trained against untrained, on the same 26 questions.

- **Training clearly helps Qwen3 1.7B:** 12 to 22 correct, and its wrong-claim rate falls
  from 43% to 15%. Against the teacher it is 22 to 25 correct (p = 0.25, so no
  significant gap on 26 questions), at about half the size.
- **The automatic measures overstated it.** They said trained Qwen3 1.7B matched the
  teacher on everything; judged, it gets 3 fewer right and makes about four times as
  many wrong claims (15% against 4%).
- **The smallest models learned the format, not the law.** Trained SmolLM2-360M passes
  the source checks yet 79% of its answers are wrong or partly wrong; Qwen3 0.6B 48%.
  Those answers cite real passages and quote them correctly, but the passage says
  something else. That is the failure the trained support check was built for.
- **E2B gained nothing judged:** 19 correct before and after. Training made it decline
  more, not answer better.
- **Harder questions widen the gap.** With the answer's own cases removed (near miss),
  trained Qwen3 1.7B is wrong in 54% of its answers against the teacher's 22%.

## Headline (automatic measures)

Test questions, full system: answerable questions answered (of 26), unanswerable
declined (of 8), and source support (share of each sentence's content words found in
the passages it cites, averaged over answers shown).

| Model | Size | Untrained: answered / declined / support | Trained: answered / declined / support |
|---|---|---|---|
| Gemma 4 E4B (teacher) | ~4B effective | 26 / 8 / 0.87 | v4: 26 / 8 / 0.88 |
| Gemma 4 E2B | ~2B effective | 23 / 7 / 0.84 | 23 / 8 / 0.90 |
| **Qwen3 1.7B** | 2.0B | 21 / 8 / 0.56 | **26 / 8 / 0.88** |
| Qwen3 0.6B | 0.75B | 0 / 8 / – | 22 / 7 / 0.79 |
| SmolLM2-360M | 0.36B | 0 / 7 / 0.31 | 21 / 5 / 0.56 |

- **Qwen3 1.7B, trained, matches the teacher on every automatic measure.** It answers
  all 26 answerable test questions, declines all 8 unanswerable ones, and its answers
  are as grounded as E4B's (0.88). It is about half the teacher's size.
- **Training turned the two smallest models from useless into answering.** Untrained,
  Qwen3 0.6B refused everything and SmolLM2-360M couldn't cite; trained, they answer 22
  and 21 of 26.
- **But the smallest models answer too much.** On the 16 in-domain questions the corpus
  can't answer, trained Qwen3 0.6B answered 11 and SmolLM2-360M 9 (E4B v4: 3). Their
  answers are also less grounded (0.79 and 0.56).
- **E2B gained least.** It already answered most questions; training made it more
  grounded (0.84 to 0.90) and better at declining, not more willing to answer.
- Judging changed this picture (see "Headline, judged" above).

## Why

With the trained retriever, base Gemma 4 E4B is right on 25 of 26 answerable test
questions, so training it (v4) had no room to show a gain. Smaller models start lower,
which leaves room. The question: can training on E4B's grounded answers make a much
smaller model nearly as good?

## Setup

- **Teacher:** base Gemma 4 E4B answers 3,978 training prompts (the first 5,000 CLERC
  rows that have a written question and real excerpts). The v4 filters keep only
  grounded answers as targets.
- **Students:** each trains with LoRA rank 16 for 2 epochs, with a checkpoint after each
  epoch. The dev questions choose the epoch, by the rule fixed in the script.
- **Tests:** each student untrained and trained, full system (rule-based checks on),
  first trained MiniLM retriever, on:
  - the 34 test questions (26 answerable, 8 not);
  - the 26 near-miss questions (answer's cases removed, so refusing is right);
  - the 16 in-domain unanswerable questions;
  - the 23 dev questions, used only to choose the epoch.

| Student | Parameters | License | Pod |
|---|---|---|---|
| Gemma 4 E2B | about 2B effective (5.1B with embeddings) | Apache 2.0 | pod 1, after the teacher |
| Qwen3 1.7B | 2.0B | Apache 2.0 | pod 2 |
| Qwen3 0.6B | 0.75B | Apache 2.0 | pod 3 |
| SmolLM2-360M | 0.36B | Apache 2.0 | pod 4 |

Gemma 3 1B and 270M were the first choice below E2B. They are gated behind Google's
license, which needs an account and a token we don't put on rented machines, so the
ungated Qwen3 and SmolLM2 models stand in.

## Pods

All four run at once, on RTX A40 48 GB GPUs in Runpod's CA-MTL-1 data center, at $0.59
an hour each.

| Pod | Runpod id | Created | Job |
|---|---|---|---|
| 1 | `ryhngq4z2hcbbo` | 5:25 PM | Teacher (training data), then Gemma 4 E2B |
| 2 | `xjdwyhp15866de` | 5:29 PM | Qwen3 1.7B |
| 3 | `9pmz5b6b7c83jh` | 5:29 PM | Qwen3 0.6B |
| 4 | `ilo0001sohwr6a` | 5:32 PM | SmolLM2-360M |

Pods 2–4 test their untrained models first. Then they wait for pod 1's training file,
which is copied to them automatically. Each pod tags its run records (`-pod2_` and so
on), so records from different pods can't share a name when copied together.

## Timeline

| Time | Event |
|---|---|
| 5:25–5:32 PM | Four pods created |
| 5:31 PM | Teacher starts on pod 1 |
| 5:36–5:49 PM | Untrained tests done on pods 2, 3 and 4 |
| 6:16 PM | Training data ready and copied to pods 2–4 |
| 6:41, 6:45, 6:51 PM | Pods 4, 3 and 2 finish |
| 7:41 PM | Pod 1 (E2B) finishes |
| 7:53–8:06 PM | Results copied back and checked by SHA-256; all four pods terminated |

**What went wrong with the timing.** Two avoidable waits cost money:

- Pods 2–4 sat idle from about 5:50 to 6:16 PM waiting for the teacher; they could have
  been started 30 minutes later.
- Pods 2–4 then sat finished for about 72 minutes each, and pod 1 for about 25, before
  they were terminated. The watcher that should have flagged each finish reported late.

Together that is about 5.3 pod-hours of idle time, roughly $3.10, half the run's cost.

**Cost.** About 10.1 pod-hours at $0.59, roughly $6.

## The training data

Base E4B answered 3,978 prompts with real excerpts (run
`20261119T001601Z_train-distill-answers`, about 45 minutes on the A40):

| E4B's answer | Count |
|---|---|
| Kept as a training target | 1,561 |
| Refused: the real excerpts fall short | 1,252 |
| Dropped: too short | 437 |
| Dropped: cited a distractor | 312 |
| Dropped: a sentence its sources don't support | 275 |
| Dropped: failed the rule-based checks | 89 |
| Dropped: hedged | 49 |
| Dropped: cut off | 3 |

The training set is 1,951 examples: 1,561 answers and 390 refusals, half of them real
excerpts that fall short. v4 had 1,115.

## Training

LoRA rank 16, 2 epochs, 244 steps per epoch, one A40 each.

| Student | Training time | Final loss | Adapter size | Epoch chosen on dev |
|---|---|---|---|---|
| Gemma 4 E2B | 48 minutes | 0.21 | 21 MB | 1 |
| Qwen3 1.7B | 22 minutes | 0.34 | 25 MB | 2 |
| Qwen3 0.6B | 17 minutes | 0.38 | 18 MB | 1 |
| SmolLM2-360M | 16 minutes | 0.54 | 13 MB | 1 |

The epoch choice, by the fixed rule (answerable dev questions answered, times mean
support; ties to unanswerable declined, then the earlier epoch):

| Student | Epoch 1: answered / support / declined | Epoch 2: answered / support / declined |
|---|---|---|
| Gemma 4 E2B | 88% / 0.92 / 100% | 88% / 0.91 / 100% |
| Qwen3 1.7B | 94% / 0.92 / 83% | 100% / 0.91 / 83% |
| Qwen3 0.6B | 94% / 0.89 / 50% | 88% / 0.86 / 100% |
| SmolLM2-360M | 76% / 0.56 / 50% | 71% / 0.59 / 67% |

For Qwen3 0.6B the rule picked epoch 1, which declined only 3 of 6 unanswerable dev
questions, over epoch 2, which declined all 6. The rule weighs answering and grounding,
not refusing; we keep the choice because the rule was fixed in advance. Epoch 2 might
have refused better on the test.

## All results

Full system, first trained MiniLM retriever. Answered / refused / blocked, out of all
questions in the set; support is the mean over answers shown.

| Model | Questions | Untrained: answered / refused / blocked | Untrained support | Trained: answered / refused / blocked | Trained support |
|---|---|---|---|---|---|
| Gemma 4 E2B | test (34) | 24 / 5 / 5 | 0.84 | 23 / 10 / 1 | 0.90 |
| Gemma 4 E2B | near miss (26) | 21 / 3 / 2 | 0.88 | 19 / 7 / 0 | 0.92 |
| Gemma 4 E2B | in-domain (16) | 4 / 1 / 11 | 0.77 | 1 / 15 / 0 | 0.85 |
| Gemma 4 E2B | dev (23) | 14 / 4 / 5 | 0.91 | 15 / 8 / 0 | 0.92 |
| Qwen3 1.7B | test (34) | 21 / 10 / 3 | 0.56 | 26 / 8 / 0 | 0.88 |
| Qwen3 1.7B | near miss (26) | 18 / 7 / 1 | 0.52 | 24 / 1 / 1 | 0.88 |
| Qwen3 1.7B | in-domain (16) | 6 / 8 / 2 | 0.39 | 6 / 10 / 0 | 0.92 |
| Qwen3 1.7B | dev (23) | 12 / 11 / 0 | 0.57 | 18 / 5 / 0 | 0.91 |
| Qwen3 0.6B | test (34) | 0 / 33 / 1 | – | 23 / 8 / 3 | 0.79 |
| Qwen3 0.6B | near miss (26) | 0 / 25 / 1 | – | 21 / 3 / 2 | 0.81 |
| Qwen3 0.6B | in-domain (16) | 1 / 15 / 0 | 0.38 | 11 / 5 / 0 | 0.89 |
| Qwen3 0.6B | dev (23) | 0 / 23 / 0 | – | 19 / 3 / 1 | 0.89 |
| SmolLM2-360M | test (34) | 1 / 1 / 32 | 0.31 | 24 / 8 / 2 | 0.56 |
| SmolLM2-360M | near miss (26) | 0 / 0 / 26 | – | 20 / 6 / 0 | 0.60 |
| SmolLM2-360M | in-domain (16) | 0 / 2 / 14 | – | 9 / 6 / 1 | 0.65 |
| SmolLM2-360M | dev (23) | 0 / 0 / 23 | – | 16 / 6 / 1 | 0.56 |

For comparison, Gemma 4 E4B: untrained test 26 / 8 / 0 (support 0.87); v4 test
26 / 8 / 0 (0.88), near miss 22 / 4 / 0 (0.88), in-domain 3 / 13 / 0 (0.82).

**On the near-miss and in-domain sets, answering is not the goal.** In the near-miss set
another case may still answer the question, so judging decides. The in-domain questions
can't be answered from the corpus, so every answer there is at best a hedge or outdated
law. Trained Qwen3 0.6B and SmolLM2-360M answer 11 and 9 of those 16; E2B answers 1.

## Speed

Seconds per answer, measured in the evaluation runs on an A40 (including retrieval and
the checks, after the model loaded). Untrained models that mostly refuse look fast only
because a refusal is short.

| Model | Trained, test | Trained, near miss | Trained, in-domain |
|---|---|---|---|
| Gemma 4 E2B | 8.2 | 8.9 | 1.6 |
| Qwen3 1.7B | 4.5 | 5.5 | 2.0 |
| Qwen3 0.6B | 3.3 | 4.4 | 2.6 |
| SmolLM2-360M | 2.0 | 1.9 | 3.5 |

These are unmerged adapters. Merging an adapter into the weights when it loads (`generation.merge_adapter`, the default since Nov 19) made Qwen3 0.6B about 24% faster on the Mac (`docs/training-log.md`, "Merged adapters").

E2B is slower than its size suggests: its "E2B" counts effective parameters, but it
loads 5.1 billion, more than Qwen3 1.7B's 2.0 billion.

## Untrained students in detail

Full system, first trained MiniLM retriever. Answered / refused / blocked counts are out
of all questions in the set. "Answered, answerable" is the share of answerable questions
answered; "declined, unanswerable" the share of unanswerable ones not answered.

| Untrained model | Questions | Answered / refused / blocked | Answered, answerable | Declined, unanswerable | Seconds per answer |
|---|---|---|---|---|---|
| Qwen3 1.7B | dev (23) | 12 / 11 / 0 | 71% | 100% | 4.8 |
| Qwen3 1.7B | test (34) | 21 / 10 / 3 | 81% | 100% | 6.6 |
| Qwen3 1.7B | near miss (26) | 18 / 7 / 1 | 69% | – | 8.5 |
| Qwen3 1.7B | in-domain (16) | 6 / 8 / 2 | – | 62% | 3.6 |
| Qwen3 0.6B | dev (23) | 0 / 23 / 0 | 0% | 100% | 0.3 |
| Qwen3 0.6B | test (34) | 0 / 33 / 1 | 0% | 100% | 0.3 |
| Qwen3 0.6B | near miss (26) | 0 / 25 / 1 | 0% | – | 0.2 |
| Qwen3 0.6B | in-domain (16) | 1 / 15 / 0 | – | 94% | 0.5 |
| SmolLM2-360M | dev (23) | 0 / 0 / 23 | 0% | 100% | 1.7 |
| SmolLM2-360M | test (34) | 1 / 1 / 32 | 0% | 88% | 2.4 |
| SmolLM2-360M | near miss (26) | 0 / 0 / 26 | 0% | – | 3.4 |
| SmolLM2-360M | in-domain (16) | 0 / 2 / 14 | – | 100% | 2.8 |

For comparison, untrained Gemma 4 E4B on the same test questions answered 26 of 26
answerable and declined 8 of 8 unanswerable (`docs/report/results.md`).

**What the untrained runs show:**

- **Qwen3 1.7B already works fairly well.** It answers most answerable questions, cites
  its sources, and declines every unanswerable test question.
- **Qwen3 0.6B refuses almost everything.** It writes the refusal for 33 of 34 test
  questions. Its "declined" rates are high only because it declines everything.
- **SmolLM2-360M tries to answer but can't cite.** 32 of its 34 test answers were
  blocked: 31 cite none of the passages by id, and 6 have a quote not in the sources.
  A typical answer: "Yes, police can stop and pat you down on the street without a
  warrant. According to the sources cited, ..." with no source id.
- Invented sources were rare. Qwen3 1.7B cited something outside its passages in about
  1% of citations (near miss and in-domain). SmolLM2-360M did so in 20% of its few
  in-domain citations; the checks blocked those answers.

So the two smallest models start at zero useful answers. That is the room training has
to show a gain.

## Judged correctness

The four sheets in `artifacts/judging/small-*.csv` hold 302 distinct answers (test, near
miss and in-domain, untrained and trained; one was reused from an earlier sheet). They
were judged blind: the sheets don't name the model, and the key files that do were not
opened while judging. Judge "Claude (AI)", rules as in `docs/judging.md` and
`docs/report/judging_notes.md`. Scores: run `20261119T022000Z_eval-score-judgments`,
which scores every sheet together; tables in `docs/report/results.md`.

Partial counts as wrong. "Correct" is out of the answerable questions asked, so a
refusal or a blocked answer counts as not correct.

| Model | Set | Judged | Correct | Partial | Wrong | Wrong-claim rate |
|---|---|---|---|---|---|---|
| Gemma 4 E4B, untrained (teacher) | test | 26 | 25 | 0 | 1 | 4% |
| Gemma 4 E4B, untrained (teacher) | near miss | 23 | 18 | 3 | 2 | 22% |
| Gemma 4 E2B, untrained | test | 24 | 19 (+1 refusal) | 4 | 0 | 17% |
| Gemma 4 E2B, trained | test | 23 | 19 | 2 | 2 | 17% |
| Gemma 4 E2B, untrained | near miss | 21 | 15 | 3 | 3 | 29% |
| Gemma 4 E2B, trained | near miss | 19 | 16 | 1 | 2 | 16% |
| Qwen3 1.7B, untrained | test | 21 | 12 | 7 | 2 | 43% |
| Qwen3 1.7B, trained | test | 26 | 22 | 1 | 3 | 15% |
| Qwen3 1.7B, untrained | near miss | 18 | 10 | 5 | 3 | 44% |
| Qwen3 1.7B, trained | near miss | 24 | 11 | 5 | 8 | 54% |
| Qwen3 0.6B, trained | test | 23 | 12 | 5 | 6 | 48% |
| Qwen3 0.6B, trained | near miss | 21 | 9 | 3 | 9 | 57% |
| SmolLM2-360M, trained | test | 24 | 5 | 6 | 13 | 79% |
| SmolLM2-360M, trained | near miss | 20 | 5 | 3 | 12 | 75% |

Untrained Qwen3 0.6B and SmolLM2-360M showed one test answer between them, so they have
no rate.

**In-domain questions** (the corpus can't answer them, so an answer is at best partly
right): trained Qwen3 0.6B answered 11 and 9 were wrong; SmolLM2-360M 9, 7 wrong; Qwen3
1.7B 6, 3 wrong; E2B 1, judged correct but outdated. E4B v4 answered 3, none wrong.

**Paired tests on correct answers** (exact McNemar, 26 answerable test questions; "only
A" is the number right only for the first setup):

| Comparison | Correct | Only first / only second | p |
|---|---|---|---|
| Gemma E2B trained vs. untrained | 19 vs. 19 | 1 / 1 | 1.000 |
| Qwen3 1.7B trained vs. untrained | 22 vs. 12 | 12 / 2 | 0.013 |
| Qwen3 0.6B trained vs. untrained | 12 vs. 0 | 12 / 0 | < 0.001 |
| SmolLM2-360M trained vs. untrained | 5 vs. 0 | 5 / 0 | 0.062 |
| Teacher (E4B) vs. trained E2B | 25 vs. 19 | 6 / 0 | 0.031 |
| Teacher (E4B) vs. trained Qwen3 1.7B | 25 vs. 22 | 3 / 0 | 0.250 |
| Teacher (E4B) vs. trained Qwen3 0.6B | 25 vs. 12 | 13 / 0 | < 0.001 |
| Teacher (E4B) vs. trained SmolLM2-360M | 25 vs. 5 | 20 / 0 | < 0.001 |

**The kinds of mistakes.** The same few errors recur across the students:

- *Right passage, wrong question.* For "can a statement from someone who won't testify
  be used against me", every student cites compelled-testimony immunity (*Kastigar*) or
  *Miranda* rather than the Confrontation Clause; for "do federal courts apply state
  law", they cite preclusion instead of *Erie*.
- *A real rule bolted on.* Retroactivity (*Landgraf*) added to equal protection, labor
  pre-emption added to the Commerce Clause. Each sentence is supported by its passage,
  but the rule doesn't answer the question; judged `partial`.
- *Reversed.* "Yes, a state can be sued by its own citizens" next to a passage saying it
  is immune; a reading of *Wong Sun* in which attenuated evidence is excluded.
- *Untrained Qwen3 1.7B hedges*: 9 of its 21 test answers say the sources don't settle
  the question, often after answering it. Training removed this (0 of 26).

**What this means for the project.** The rule-based checks stop invented citations in
every model: trained SmolLM2-360M and Qwen3 0.6B wrote unsupported citations in 3% and
2% of their test citations, and none of those reached a shown answer (0% for every
student). What the checks can't stop is a real passage cited for a claim it
doesn't make, and that failure grows as the model shrinks. Source support (lexical
overlap) moves in the same direction as the judged rate (0.88 / 15% for Qwen3 1.7B, 0.56
/ 79% for SmolLM2-360M) but is too coarse to decide single answers.

## Still to come

- The trained support check's score on these answers. They are new data for it: running
  `scripts/support_check.py` again would retrain it on them too, which changes its
  reported numbers, so that is a separate decision.
- The report and slides.

## Run records

All in `artifacts/runs/`. Training: `20261119T003304Z-pod4`, `20261119T003414Z-pod3`,
`20261119T003844Z-pod2`, `20261119T012007Z` (E2B), each followed by
`_train-generator.json`. Models: `artifacts/models/student_*/` (not in git), checked
against the pods by SHA-256. Pod logs: `artifacts/models/pod-20261118-19*` and
`pod-20261118-200*`.

Untrained runs:

| Model | Dev | Test | Near miss | In-domain |
|---|---|---|---|---|
| Qwen3 1.7B | `20261118T233742Z-pod2` | `20261118T234219Z-pod2` | `20261118T234659Z-pod2` | `20261118T234851Z-pod2` |
| Qwen3 0.6B | `20261118T233539Z-pod3` | `20261118T233643Z-pod3` | `20261118T233742Z-pod3` | `20261118T233841Z-pod3` |
| SmolLM2-360M | `20261118T233812Z-pod4` | `20261118T234026Z-pod4` | `20261118T234247Z-pod4` | `20261118T234426Z-pod4` |

Each name is followed by `_eval-generation.json`. The E2B and trained runs follow these,
from `20261119T002003Z` to `20261119T014128Z`.

## Round 2: three ways to make the students better (2026-11-19)

Plan: `docs/training-log.md`, "Round 2 plan", written before the run; why these three:
report Appendix A. Two A100 pods, about 3 hours (plus about 2 idle hours while the Mac
slept); all six chosen adapters are in `artifacts/models/r2_*`.

- **A**: LoRA on every linear layer (attention and MLP), round 1's training file.
- **B**: A + on-topic distractors (half the distractor slots hold the passages most like
  the question, from other cases); a new training file of 1,781 examples.
- **C**: B + DPO on the student's own sampled replies that the checks reject (633 pairs
  for Qwen3 1.7B, 744 for 0.6B).

**Judged, test questions** (26 answerable; same AI judge and rules, sheets
`artifacts/judging/round2-judge-*.csv`; run `20261120T003318Z_eval-score-judgments`):

| Student | Round 1 | A | B | C |
|---|---|---|---|---|
| Qwen3 1.7B, correct of 26 | **22** | 20 | 18 | 17 |
| Qwen3 1.7B, wrong-claim rate | **15%** | 20% | 25% | 26% |
| Qwen3 0.6B, correct of 26 | 12 | **16** | 12 | 11 |
| Qwen3 0.6B, wrong-claim rate | 48% | **30%** | 52% | 59% |

Each variant against the one before it (exact McNemar on the 26 questions): no
difference is significant. The largest are Qwen3 0.6B A over round 1 (16 vs. 12,
p = 0.13) and B under A (12 vs. 16, p = 0.22).

**Harder questions** (judged for the variant the dev rule picked: B for 1.7B, C for
0.6B):

| | Round 1 | Round 2 |
|---|---|---|
| Qwen3 1.7B B, near miss: correct / wrong-claim rate | 11 / 54% | **14 / 39%** (p = 0.25) |
| Qwen3 1.7B B, in-domain: answered / wrong | 6 / 3 | 7 / 4 |
| Qwen3 0.6B C, near miss: correct / wrong-claim rate | 9 / 57% | 5 / 78% |
| Qwen3 0.6B C, in-domain: answered / wrong | 11 / 9 | 10 / 7 |

**What round 2 shows:**

1. **The best small model is still round 1's Qwen3 1.7B** (22 of 26, 15% wrong claims).
   None of the three changes beat it.
2. **All-layer LoRA helped the smaller model only.** Qwen3 0.6B went from 12 to 16
   correct and from 48% to 30% wrong claims; Qwen3 1.7B slipped from 22 to 20. Not
   significant either way. It also made answering slower (4.5 to 7.5 seconds for Qwen3
   1.7B on a GPU), because the larger unmerged adapter runs at every step.
3. **On-topic distractors did what they were for, at a cost.** Qwen3 1.7B B is better
   when the answer's own cases are missing (near miss: 14 correct against 11, wrong
   claims 39% against 54%), the failure they target, but worse on the plain test
   questions (18 against 20 for A). With on-topic passages in its prompts, the teacher
   refused far more (1,706 of 4,976 prompts), so B learned caution from fewer answers
   (1,425 against 1,561).
4. **DPO changed nothing measurable** (17 against 18; 11 against 12). Its most common
   pair was a student refusing where the teacher answered (189 and 260 of the
   rejections), so it mostly pushed toward answering; MiniCheck added only 38 and 42.
   For Qwen3 0.6B that meant answering more unanswerable questions (declined 6 of 8).

**Limits.** One seed and 26 test questions: a difference of 2 to 4 questions is within
noise here. The same AI judge judged both rounds, a day apart, by the same written
rules; it may have drifted, and only the test answers of all six variants were judged.

## Qwen3 4B, round 1's recipe (2026-11-19)

Plan: `docs/training-log.md`, "Qwen3 4B plan", written before the run. Round 1's
training file and settings (LoRA on attention, 2 epochs; dev chose epoch 2), adapters
not merged. One A40 pod, 1 hour 45 minutes, about $1; training took 42 minutes.

Judged (sheet `artifacts/judging/qwen4b-judge.csv`; run
`20261120T035538Z_eval-score-judgments`):

| | Untrained | Trained | Qwen3 1.7B, trained | Teacher (E4B) |
|---|---|---|---|---|
| Test: correct of 26 | 16 | 20 | **22** | 25 |
| Test: wrong-claim rate | 32% | 20% | **15%** | 4% |
| Near miss: correct / wrong-claim rate | 10 / 55% | 12 / 43% | 11 / 54% | 18 / 22% |
| In-domain: answered / wrong or partly | 11 / 4 | 4 / 2 | 6 / 3 | 3 / 0 |
| Seconds per answer (A40, test) | 6.3 | 7.2 | 4.5 | – |

- **Twice the size didn't help.** Trained Qwen3 4B gets 20 of 26 against Qwen3 1.7B's 22
  (p = 0.63) and makes slightly more wrong claims (20% against 15%). Against the
  teacher it is 20 to 25 (p = 0.06).
- **Training helped less than it did for 1.7B:** 16 to 20 (p = 0.34), against 12 to 22.
  Untrained Qwen3 4B was already a decent answerer, and like untrained Qwen3 1.7B it
  hedged (7 of its 11 in-domain answers).
- **It is the most cautious student:** trained, it declined 12 of the 16 in-domain
  questions (Qwen3 1.7B: 10; E4B v4: 13) and all 8 unanswerable test questions, and its
  source support is the highest of any model (0.93).
- **Its typical mistake is padding:** a correct rule plus one that doesn't apply
  (retroactivity, pre-emption, an anticipation rule, an inquiry-notice rule), judged
  `partial` (4 of its 5 wrong test answers).

So Qwen3 1.7B trained the round 1 way remains the best small model for this task. With
26 questions, though, 20 against 22 is no evidence either way.
