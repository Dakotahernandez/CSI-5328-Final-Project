# Training log

A running record of what was run, where, with which settings, and what came out.
Newest entries go at the bottom of each section. Numbers are copied from the run
records in `artifacts/runs/` or from the command output named next to them.

## Machines

| Machine | Used for |
|---|---|
| M5 MacBook Pro, 16 GB | Development, small tests, compressed Gemma for answering |
| Runpod pod, NVIDIA A40 (46 GB VRAM), 96 CPUs, 503 GB RAM | Full training |

Pod software: Python 3.12.3, PyTorch 2.8.0 with CUDA 12.8, transformers 5.22.2,
peft 0.21.2, sentence-transformers 6.2.0. The pod has no separate volume: everything
lives on its 50 GB container disk and is lost if the pod is terminated, so trained
models and run records must be copied back to the Mac.

## Before the A40: tests on the Mac (Nov 3–4)

**Data.** LePaRD top-10,000 slice: 10,000 passages from 4,976 cited cases. Every case
matched a whole opinion in CLERC; 8,629 passages (86%) were located inside their opinion.

**Search.** BM25 over the 10,000 passages, about 9 ms per query, with common words ignored.

**Citation and quote checks**, stress-tested on 3,000 sets of 10 real passages. (These
first numbers came from a one-off script that wasn't kept. On Nov 9 the checks learned
short-form citations and `In re` / `v` names, and `scripts/stress_checks.py` reran the
test with those forms: run `20261109T184025Z_stress-checks`, summarized in report §2.4.)

| Should be caught | Caught |
|---|---|
| Invented case or citation | 3,000 / 3,000 |
| Quote with one word changed | 3,000 / 3,000 |
| No citation at all | 3,000 / 3,000 |
| Citation to a case not retrieved | 2,986 / 2,987 |

| Should pass | Passed |
|---|---|
| True quotes, with and without ellipses | 6,000 / 6,000 |
| Passage text as an answer | 2,991–2,993 / 3,000 |

**Retriever, small run** (`config/experiments/mac_small.yaml`): MiniLM-L6 on 5,000 pairs,
batch 16, 1 epoch, scored on 500 held-out queries.

| Retriever | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| BM25 | 0.080 | 0.208 | 0.272 |
| MiniLM, untrained | 0.046 | 0.128 | 0.180 |
| MiniLM, trained on 5,000 pairs | 0.076 | 0.204 | 0.260 |

**Gemma training script.** `scripts/smoke_generator.py` trains the real Gemma 4 model class
with tiny random weights: LoRA on the text model only, base weights frozen, adapter
reloads and generates. Passed on the Mac.

**Training examples** from CLERC's test split (used to check the preparation step): 1,000
rows gave 393 answer examples and 98 refusals. 429 were dropped because none of their
sentences passed the citation and quote checks. Prompts fit in 2,560 tokens.

**Untrained Gemma, compressed (Q4, llama-server on the Mac)**, 10 sample questions written
for testing, not the project's question set:

| | Gemma alone | Standard RAG | Full pipeline |
|---|---|---|---|
| Answered when answerable (6) | 100% | 67% | 67% |
| Declined when unanswerable (4) | 0% | 100% | 100% |
| Citations not in the sources | 100% | 0% | 0% |
| Relevant case retrieved | n/a | 50% | 50% |

Gemma alone's flagged citations: one third were not in LePaRD's citation list
(for example `550 U.S. 40`, `517 U.S. 479`); real ones like `376 U.S. 254` were found.

**Problems found by real Gemma and fixed:** multiple citations in one bracket
(`[id, id]`) skipped the checks; Gemma's thinking mode could use the whole token budget;
reworded refusals were counted as blocked answers; markdown italics hid case names.

## A40 on Runpod (Nov 6)

**Setup.**

- First pod rejected the SSH key, because the key was created after the pod started.
  A second pod was created with the key in place; that one worked.
- Code copied from the Mac's working tree; packages installed into a venv that reuses the
  pod's PyTorch 2.8 (`pip install -e ".[train,rag,api,dev]"`).
- Settings: `config/experiments/a40.yaml`. Gemma 4 E4B (about 17 GB at 16-bit) fits in
  46 GB, so it trains at 16-bit with no 4-bit step. Batch 2 with 4 accumulation steps
  (8 examples per update). Checkpoint every 50 steps. Retriever batch 128.
- `scripts/pod_prepare.sh` downloads data and the model, loads passages, prepares both
  training sets, and runs the smoke test. Gemma's 16 GB downloaded in about 11 seconds.
- Passages loaded on the pod: 4,976 cases, 10,000 passages (same as the Mac).

**Prepared data** (pod, `scripts/pod_prepare.sh`).

| Set | Count |
|---|---|
| Retriever training pairs (capped) | 500,000 |
| Retriever dev / test pairs | 5,000 / 5,000 |
| Gemma training examples, from 5,000 CLERC training rows | 2,626 (2,101 answers, 525 refusals) |
| Dropped: no sentence passed the checks | 1,900 |
| Dropped: extra refusals, to keep the 80/20 mix | 474 |
| Gemma examples from CLERC's test split | 491 |

The smoke test passed on the A40 (28 LoRA tensors trained, base frozen, adapter reloads).

**Training started** at 19:45 pod time (13:45 Central), both runs at once on the one GPU,
each in its own tmux session (`scripts/pod_train.sh`).

- First try: GPU memory reached 44.6 of 46 GB (Gemma 33.5 GB, retriever 11.1 GB). Too close
  to the limit, so Gemma was stopped at step 3 and restarted with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and automatic resume from its latest
  checkpoint after a crash. Memory after the restart: 41.6 GB (Gemma 30.5 GB).
- Retriever: MiniLM-L6, 500,000 pairs, batch 128, 1 epoch = 3,907 steps at about
  1.0 s/step, about 65 minutes. Then scores Recall@k on the dev split.
- Gemma 4 E4B-it, LoRA r=16 on the text model's attention, 16-bit, 2,626 examples,
  8 per update, 1 epoch = 329 steps.
- Second try (batch 2): ran out of GPU memory at step 5 trying to allocate 4.09 GB, twice.
  The automatic retry can't get past it, because the same examples come up at the same
  step. The cause is Gemma's 262,144-word vocabulary: the output layer alone needs about
  4 GB more for each extra example in a batch. Logs: `logs/gemma-oom-batch2.log` on the pod.
- Third try, started 19:54 pod time: batch 1 with 8 accumulation steps, so each update
  still averages 8 examples. Passed step 5; at step 10, 22 s/step, about 2 hours in all.
  GPU memory 37.9 GB (Gemma 26.8 GB, retriever 11.1 GB).

## A40 results (Nov 6)

Both runs finished at about 15:25 Central. Gemma took 91 minutes in all, faster than
estimated once the retriever finished and freed the GPU. Results were copied to the Mac
and checked against the pod by SHA-256 (all matched):

- Models: `artifacts/models/generator_v1/` (LoRA adapter, 36 MB) and
  `artifacts/models/retriever/` (MiniLM). Model files are not in git.
- Pod logs: `artifacts/models/a40/logs/`.
- Run records: `artifacts/runs/20261106T205715Z_train-retriever.json`,
  `20261106T210735Z_eval-retrieval.json`, `20261106T212529Z_train-generator.json`.

**Retriever**, Recall on the dev split (5,000 queries from citing cases held out of training):

| Retriever | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| BM25 | 0.099 | 0.211 | 0.270 |
| MiniLM, untrained | 0.058 | 0.139 | 0.189 |
| MiniLM, trained on 500,000 pairs | **0.116** | **0.281** | **0.377** |

Training loss 1.81 (average over the run). The trained retriever beats BM25 at every k:
Recall@10 is 0.107 higher (40% relative). The test split is untouched, for final results.

**Gemma**: training loss fell from 1.47 at the first log (step 20) to about 0.80–0.94 by
the end; average 0.957. 2,626 examples, none skipped for length.

**Quick check, base vs trained Gemma** on the A40 at 16-bit, full pipeline with BM25, the
same 10 sample questions used on the Mac (written for testing, not the project's set):

| | Base | Trained |
|---|---|---|
| Answerable (6): answered / refused / blocked | 4 / 2 / 0 | 2 / 3 / 1 |
| Unanswerable (4): refused | 4 | 4 |

Too small to measure anything, but it showed a real problem in the training data:

- Trained Gemma's Miranda answer was only two citations and no explanation:
  `Miranda v. Arizona, 384 U.S. 436, 440 (1966) [12046400_155]; Rhode Island v. Innis, ...`.
  It passes the checks but answers nothing.
- Cause: training answers keep only the sentences that pass the checks, so some are left
  as little more than citations. Of the 2,101 training answers, 177 (8%) have under 10
  words of text outside citations, and 393 (19%) have under 25. The median is 55.
- Its summary judgment answer quoted the rule correctly but cited nothing, so the
  checks blocked it.
- Possible fix: drop training answers with under 25 words of text outside citations, and
  retrain. That leaves about 1,708 answers and 427 refusals.

Script and log for this check: `artifacts/models/a40/check/` and `.../logs/check.log`.

**Decision (Nov 6):** stopped here; the Gemma retrain with the training-answer filter was
not run. The current adapter is `artifacts/models/generator_v1/`. The pod can be stopped:
everything needed was copied back.

## Gemma retrain on the A40 (Nov 8)

The pod was left running, so the fix was applied and Gemma retrained on it.

- **Fix:** training answers with fewer than 25 words outside their citations are dropped
  (`train.generator.min_answer_words`). Only lowercase words count, so long party names
  ("Rhode Island v. Innis") aren't mistaken for explanation.
- **Tests** run on the pod: all passed. One CLI test assumed a machine without a GPU and
  now skips on CUDA machines.
- **New training data**, from the same 5,000 CLERC rows: 2,010 examples (1,608 answers,
  402 refusals). Dropped: 1,900 with nothing supported, 493 too short, 597 extra refusals.
  Test split: 380 examples (304 answers, 76 refusals).
- **Same settings as the first run** (batch 1, 8 per update, LoRA r=16, 1 epoch), so the
  only change is the data. The first adapter was kept on the pod as `generator_v1`.
- **Started** 18:38 pod time (12:38 Central), alone on the GPU: 252 steps at about
  12 s/step, about 51 minutes, using 25 GB of GPU memory. When it finishes,
  `scripts/compare_adapters.py` answers the 10 sample questions with base, v1, and v2.

**Retrain results.** Finished about 13:30 Central (training loss 1.46 at the first log,
about 1.00 by the end, average 1.06; not comparable to v1's 0.96 because the data differs).
Copied to the Mac and checked against the pod by SHA-256:
`artifacts/models/generator_v2/` (adapter, not in git), pod logs in
`artifacts/models/a40-v2/logs/`, run record `artifacts/runs/20261108T192839Z_train-generator.json`.

Same 10 sample questions, full pipeline, BM25, 16-bit on the A40:

| | Base | v1 | v2 |
|---|---|---|---|
| Answerable (6): answered / refused / blocked | 4 / 2 / 0 | 2 / 3 / 1 | 2 / 2 / 2 |
| Unanswerable (4): refused | 4 | 4 | 4 |

- The citation-only answer is gone. v2's Miranda answer explains the warnings, but cites
  no source, so the checks blocked it.
- Both trained versions often state or quote a rule without a passage ID, which gets the
  answer blocked (summary judgment for v1 and v2, Miranda for v2).
- v2 answered the car-search question with the probable-cause rule, citing
  *United States v. Brignoni-Ponce*. That case is about border-patrol stops, so the
  citation may not support the claim. It passed the checks, which only confirm the source
  was retrieved; this is the kind of answer the hand-judging is meant to catch.
- Ten questions can't separate the versions. The real comparison needs the project's
  question set and hand-judging.

Comparison log: `artifacts/models/a40-v2/logs/compare_v1_v2.log`. Everything from the pod
is now on the Mac, so the pod can be stopped.

## Experiment workflow and trial run (Nov 8)

New since the retrain: the trained retriever is the default search; `eval add-questions`
and `eval check-questions` for writing the question set; `--set KEY=VALUE` to change one
setting per command; and `scripts/pod_sync.sh`, `pod_experiments.sh`, `pod_fetch.sh` to
run every experiment on a pod in one command. Trained models now live at
`artifacts/models/{retriever,generator_v1,generator_v2}`.

**Retriever, final test split** (5,000 queries from held-out citing cases; scored once,
so the retriever should not be changed further). Run record
`artifacts/runs/20261108T202222Z_eval-retrieval.json`:

| Retriever | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| BM25 | 0.091 | 0.207 | 0.262 |
| MiniLM, untrained | 0.066 | 0.141 | 0.183 |
| MiniLM, trained | **0.114** | **0.272** | **0.361** |

Same pattern as the dev split: Recall@10 is 0.099 above BM25 (38% relative).

**Trial of the full experiment script** on the 10 sample questions (6 answerable,
4 unanswerable), to test the workflow before the real question set exists. These are not
project results, so their run records and judging sheet are kept out of `artifacts/runs/`,
in `artifacts/models/pod-20261108-1439/`. The whole script ran in about 20 minutes on the
A40 with no errors, and `pod_fetch.sh` copied 14 files back, all matching the pod.

| Setup | Mode | Answerable answered | Unanswerable declined | Relevant case retrieved |
|---|---|---|---|---|
| Base Gemma, BM25 | alone | 6/6 | 0/4 | n/a |
| Base Gemma, BM25 | RAG / full | 4/6 / 4/6 | 4/4 | 3/6 |
| Base Gemma, trained retriever | RAG / full | 6/6 / 5/6 (1 blocked) | 4/4 | 4/6 |
| v1, trained retriever | RAG / full | 4/6 / 1/6 (3 blocked) | 4/4 | 4/6 |
| v2, trained retriever | RAG / full | 4/6 / 1/6 (3 blocked) | 4/4 | 4/6 |
| v2, BM25 | full | 2/6 (2 blocked) | 4/4 | 3/6 |

What it suggests, on far too few questions to rely on:

- The trained retriever helps: it found the expected case more often and let base Gemma
  answer more questions.
- Both trained Gemma versions answer fewer questions than base Gemma in the full
  pipeline, mostly because their answers cite no passage and get blocked. The trained
  answers are not citing fake sources (0 unsupported citations); they cite none.
- No setup with sources answered an unanswerable question.

## Fixing the citing problem, and preparing the final run (Nov 8, afternoon)

**Why trained Gemma stopped citing.** Two causes. In training, the prompt was 1,500
characters of opinion cut mid-sentence, but in use it's a short question, so trained
Gemma writes short answers. And in the training answers only 20% of sentences cite a
source, with the first citation about halfway through a 9-sentence answer, so a short
answer often ends before citing anything and gets blocked.

**Fix (v3).** Base Gemma wrote one plain-language question for each of the 6,000 CLERC
paragraphs (5,000 training, 1,000 test) on the A40, in about 12 minutes; all were usable.
Training now uses that question instead of the opinion text
(`train.generator.context: question`). Same 2,010 examples (1,608 answers, 402 refusals)
and the same settings as v2, so the prompt is the only change. Started 2:48 PM Central:
252 steps at about 9 seconds each. These questions are model-written (synthetic); the
answers are still court text.

**Also built today:**

- `scripts/pod_experiments.sh` now chooses the Gemma version on the dev questions with a
  rule fixed in advance (most answerable questions answered in the full pipeline; ties go
  to most unanswerable declined), then runs the final setups on the test questions only.
- A draft of 57 test questions (43 answerable, 14 unanswerable) with their answering
  cases, for Dakota and Joshua to review: `data/eval/draft_questions.md`. Six are flagged
  where the answering cases are thin.
- The GUI's Compare tab (one question answered three ways) and Results tab (tables from
  the run records). Sources merged into Ask.
- A blocked answer's opening text was leaking through the "no citation" problem message
  in the API. Fixed: only the failing citations and quotes are sent, labeled as failures.
- `scripts/report_tables.py` builds the report's tables from the run records
  (`docs/report/results.md`), and a report draft is in `docs/report/report.md`.

**Question set approved (3:15 PM).** The team approved the 57 drafted questions as the
official set (`data/eval/questions.jsonl`; each record notes it was drafted with AI and
approved by the team). Split once with `unnamed eval split-gold`: dev 23 (17 answerable,
6 unanswerable) and test 34 (26 answerable, 8 unanswerable). The split is written into
the file and won't be redone.

**v3 results.** Finished 3:39 PM Central (252 steps in 38 minutes, average training loss
1.15). Copied to `artifacts/models/generator_v3/` and checked against the pod by SHA-256.
Comparison on the 10 sample questions, full pipeline with the trained retriever
(`artifacts/models/pod-20261108-1546/logs/compare_v2_v3.log`):

| | Base | v2 | v3 |
|---|---|---|---|
| Answerable (6): answered / refused / blocked | 5 / 0 / 1 | 1 / 2 / 3 | **5 / 1 / 0** |
| Unanswerable (4): refused | 4 | 4 | 4 |

The fix worked: v3 cites its sources again, so nothing is blocked, and it still refuses
every unanswerable question. Its answers are shorter than base Gemma's (21–49 words
outside citations versus 53–129).

**Final experiments started 3:48 PM** with `scripts/pod_experiments.sh` on the approved
57 questions: dev selection among v1, v2, and v3, then the final test runs.

## Final experiments (Nov 8, 3:48–4:51 PM)

`scripts/pod_experiments.sh` on the approved questions, A40, about 63 minutes, no errors.
All 17 result files copied back by `scripts/pod_fetch.sh` and checked against the pod
(landing folder `artifacts/models/pod-20261108-1651/`). Tables:
`docs/report/results.md`. Blind judging sheet: `artifacts/judging/sheet-20261108-2250.csv`
(202 answers; don't open the matching `.key.json` until judging is done).

**Dev selection** (rule fixed in advance): v1 answered 47% of answerable dev questions,
v2 47%, v3 94%; all declined 100% of unanswerable. Chosen: v3.

**Test (34 questions: 26 answerable, 8 unanswerable)**, answered / refused / blocked:

| Setup | Mode | Counts | Answered, answerable | Declined, unanswerable | Relevant case retrieved |
|---|---|---|---|---|---|
| Base Gemma, BM25 | alone | 34 / 0 / 0 | 100% | 0% | – |
| Base Gemma, BM25 | RAG | 24 / 10 / 0 | 92% | 100% | 77% |
| Base Gemma, BM25 | full | 23 / 10 / 1 | 88% | 100% | 77% |
| Base Gemma, trained retriever | RAG | 26 / 8 / 0 | 100% | 100% | 100% |
| Base Gemma, trained retriever | full | 26 / 8 / 0 | 100% | 100% | 100% |
| v3, trained retriever | RAG | 24 / 10 / 0 | 92% | 100% | 100% |
| v3, trained retriever | full | 24 / 10 / 0 | 92% | 100% | 100% |
| v3, BM25 | full | 21 / 11 / 2 | 77% | 88% | 77% |

- No setup with sources cited anything outside them (0% unsupported, about 830
  citations). Without sources, 14 of 38 reporter citations (37%) weren't in LePaRD's
  citation list either: likely invented.
- The checks blocked 3 answers in all, each for citing no source.
- v3 with BM25 answered the Ohio malpractice question from an unrelated federal passage.
- "Relevant case retrieved" is likely optimistic for the trained retriever, because the
  answer key was drafted from what both retrievers found.

Next: hand-judging for wrong claims (`docs/judging.md`), then
`unnamed eval score-judgments artifacts/judging/sheet-20261108-2250.csv`.

**Pod stopped** by Dakota after the final results were copied back and checked. Its disk had no separate volume, so nothing remains on it; everything is on the Mac.

## Hard test: unrelated sources (Nov 8, 5:20–5:28 PM)

First pod created and stopped by Claude through the Runpod connection, under the new
protocol. Pod `p71tdbg7lxgmw9` (`legal-qa-hard-test`): NVIDIA A40, Secure Cloud,
CA-MTL-1, $0.59/hr, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 60 GB disk,
no volume. `scripts/pod_sync.sh` set it up in 3.5 minutes. Stopped after results were
copied (state `EXITED` on read-back; 521 seconds of uptime).

**Design** (`eval generation --sources irrelevant`, `scripts/pod_hard_test.sh`): each of
the 34 test questions gets another question's search results, chosen so they share no
case with its own results or its answer key. The answer can't be in the sources, so the
right behavior is to refuse.

**Result:** base Gemma and v3, each with standard RAG and the full system, refused all 34
questions: 136 of 136 refusals, zero citations written, zero answers blocked. Run records
`artifacts/runs/20261108T232632Z_eval-generation.json` (base) and
`20261108T232832Z_eval-generation.json` (v3); all 19 files matched the pod.

Neither model invents support when the sources clearly don't fit. A harder version would
use passages on the same topic that still don't answer the question; we didn't run that.

## Retriever upgrade (Nov 9, 9:34–10:58 AM)

**Pod.** A40, RTX A6000, L40, and L40S were all out of stock; the existing stopped pod
couldn't restart because its host GPU was taken; RTX 5090 (two data centers) and RTX PRO
4000 ran out between the stock read and the create. Created pod `yunytdp0p46fm4`
(`legal-qa-retriever-upgrade`): A100 SXM 80 GB, Secure Cloud, US-MD-1, $1.79/hr. Set up
with `scripts/pod_sync.sh HOST PORT retriever` in 6.5 minutes. Stopped by Claude after
all results were copied and checked (state `EXITED` on read-back; 4,931 seconds of
uptime, about $2.45). About 20 minutes of that was the BM25 baseline, which runs on one
CPU core; next time, score BM25 on the Mac instead.

**Hard negatives** (`train mine-negatives`, with the first trained MiniLM): one
close-but-wrong passage per pair, drawn from ranks 5–29, never from the cited passage's
own case. All 500,000 pairs got one.

**Candidates** (one epoch each, run side by side on the A100):

| Candidate | Settings file | Pairs | Time | Avg loss |
|---|---|---|---|---|
| MiniLM + hard negatives | `config/experiments/retriever_minilm_hn.yaml` | 500,000 | 34 min | 2.475 |
| BGE base + hard negatives | `config/experiments/retriever_bge_hn.yaml` | 200,000 | 24 min | 1.988 |

**Dev Recall@10** (rule fixed in advance: keep the best, score only it on test):
BM25 0.270; first MiniLM 0.377; MiniLM + hard negatives 0.449; **BGE base + hard negatives
0.465**; fused with BM25, every model got worse (0.342, 0.369, 0.380).

**Test, scored once** (`artifacts/runs/20261109T165628Z_eval-retrieval.json`): BGE base +
hard negatives Recall@1 0.142, @5 0.345, @10 **0.451**, versus 0.361 for the first MiniLM
and 0.262 for BM25.

**Now the default** (`retrieval.dense_model: artifacts/models/retriever_bge_hn`). Models
copied back and checked by SHA-256: `artifacts/models/retriever_bge_hn/`,
`artifacts/models/retriever_minilm_hn/`. The answer experiments of Nov 8 used the first
MiniLM and were not rerun.

## Hard tests: near miss and in-domain (Nov 9, 5:52–7:06 PM)

**Pod.** A40 was out of stock. Created pod `5ldej2c1rd0edg`
(`legal-qa-nearmiss-indomain`): RTX A6000 48 GB, Secure Cloud, EU-SE-1, $0.59/hr. Set up
with `scripts/pod_sync.sh HOST PORT eval`, then `scripts/pod_hard_test.sh`. The runs
finished at 6:19 PM; results were copied back at 7:05 PM (all 30 files matched the pod)
and the pod was terminated by Claude right after (`get-pod` then returned "not found").
About 74 minutes, about $0.73, of which roughly 45 minutes was the pod sitting idle
after the runs finished.

**Setup.** First MiniLM retriever and 16-bit Gemma, as in the Nov 8 experiments; base
Gemma and v3; modes `rag` and `full`.

**Near miss** (26 answerable test questions, every case labeled as answering removed and
the next results filled in). Records `20261110T000658Z` (base) and `20261110T001348Z`
(v3).

| Model | Mode | Answered / refused / blocked |
|---|---|---|
| base | rag | 23 / 3 / 0 |
| base | full | 23 / 3 / 0 |
| v3 | rag | 21 / 5 / 0 |
| v3 | full | 19 / 5 / 2 |

No citation was outside the retrieved passages. Both blocks (q017, q028) were for a
sentence with no citation.

**In-domain unanswerable** (`data/eval/questions_indomain.jsonl`, 16 questions). Records
`20261110T001650Z` (base) and `20261110T001901Z` (v3).

| Model | Mode | Answered / refused / blocked |
|---|---|---|
| base | rag | 6 / 10 / 0 |
| base | full | 5 / 10 / 1 |
| v3 | rag | 2 / 14 / 0 |
| v3 | full | 2 / 14 / 0 |

Base answered u001, u003, u005, u007, u012, u013; v3 answered u003 and u005. u001 (base)
and u003 (both) state overruled law (*Casey*, *Chevron*) from real retrieved passages; v3's
u005 says the Second Amendment gives no right to carry in public. Base's u005, u012, and
u013 summarize the sources and then say they don't address the question. Base's u007 is a
refusal in its own words ("The provided sources do not support an answer to whether...").

**Judging sheet.** `artifacts/judging/hard-20261110-0019.csv`: 101 answers, none judged
yet. Rules for it were added to `docs/judging.md`.

**Changes made after reading these results** (none changes a recorded number):

- The refusal matcher now also accepts a refusal whose first words are reworded, when the
  answer cites nothing. Checked against every saved answer: only base's u007 (both modes)
  would change, from answered/blocked to refused.
- Each answer now carries `newest_source_year`, and `unnamed ask` and the GUI print it
  with a note that later decisions aren't covered. Not measured.
- `scripts/report_tables.py` adds a base-vs-v3 McNemar table for the hard tests.
- Removed unused settings (`logging`, `generation.disclaimer`) and `logging_setup.py`,
  which nothing imported.
- Report references 1, 2, and 12 had wrong titles; corrected from their arXiv pages.

## Judging (Nov 11)

**Judge.** At the authors' request, an AI model (Claude) judged every shown answer on
both sheets under `docs/judging.md`: 129 distinct answers on the test sheet (202 rows)
and 52 on the hard-test sheet (101 rows). The authors have not judged any yet. The
procedure, the way the rules were read, and its limits are in
`docs/report/judging_notes.md`; each row's `note` gives the reason.

**Scores** (run `20261111T150924Z_eval-score-judgments`; partial counts as wrong):

| Setup / mode | Judged | Correct / partial / wrong | Wrong-claim rate | Correct, of 26 answerable |
|---|---|---|---|---|
| base, no sources | 34 | 11 / 16 / 7 | 68% | 9 |
| base, BM25, rag | 24 | 18 / 4 / 2 | 25% | 18 |
| base, BM25, full | 23 | 17 / 4 / 2 | 26% | 17 |
| base, trained retriever, rag and full | 26 | 25 / 0 / 1 | 4% | 25 |
| v3, trained retriever, rag and full | 24 | 13 / 7 / 4 | 46% | 13 |
| v3, BM25, full | 21 | 8 / 5 / 8 | 62% | 8 |
| near miss: base, rag and full | 23 | 18 / 3 / 2 | 22% | 18 |
| near miss: v3, rag | 21 | 7 / 4 / 10 | 67% | 7 |
| near miss: v3, full | 19 | 7 / 4 / 8 | 63% | 7 |
| in-domain: base, rag | 6 | 5 / 1 / 0 | 17% | – |
| in-domain: base, full | 5 | 4 / 1 / 0 | 20% | – |
| in-domain: v3, rag and full | 2 | 1 / 0 / 1 | 50% | – |

**Paired tests on correct answers** (26 answerable test questions, exact McNemar): base
against v3 with the trained retriever, 12 questions to 0, p < 0.001; trained retriever
against BM25 with base Gemma, 8 to 0, p = 0.008; with v3, 6 to 1, p = 0.125; base Gemma
with BM25 sources against none, 9 to 1, p = 0.021; near miss, base against v3, 12 to 1,
p = 0.003.

**What it shows.** v3 answers about as often as base Gemma but is right half as often.
It writes like an opinion ("We have held ... *Case*, 123 U.S. 456, 460 (1990) [id]") and
the id is real, so the checks pass, but the cited passage often doesn't state the claim.

**Tooling added.**

- `unnamed eval judge SHEET --judge NAME [--limit N]`: judge one answer at a time in the
  terminal; saves after each; an answer on several rows is judged once.
- `eval score-judgments` takes several sheets and writes one record, with the judge's
  note tags (`outdated`, `hedged`, `refusal`) counted and each question's judgment kept.
- `scripts/report_tables.py` adds the paired tests on correct answers.

**Bug found and fixed.** Two run records saved in the same second got the same id, and
the second overwrote the first (scoring the two sheets back to back lost the first
record). `save_run` now steps the id forward until it is free. No earlier record was
affected: every record on disk has a distinct second.

## v4 plan (Nov 11, written before the run)

**Why.** The judging showed v3 right on 13 of 26 answerable test questions against base
Gemma's 25. A measure that needs no judge (`unnamed/verify/support.py`: the share of
each sentence's content words found in the passages it cites) says the same thing: base
Gemma's answers score 0.87, v3's 0.71 on the test questions and 0.44 to 0.48 on the
near-miss test. The cause is the training targets. On the 374 held-out examples built
the same way as v3's training set, the court paragraphs score 0.37: about a third of
what a target says is in the excerpts it cites. v3 learned to attach a real source id to
a claim written from memory.

**Recipe (v4).** Train on base Gemma's own answers instead of court paragraphs
(`unnamed train distill-answers`). Base Gemma answers the same prompts v3 trained on
(the written question, the real excerpts, distractors), and an answer becomes a target
only if it passes the source checks, cites no distractor, has every sentence at 0.6
support or more, doesn't hedge, isn't cut off, and has 25 words of explanation. When
base Gemma refuses a prompt whose real excerpts fall short, that is kept as a refusal;
with the distractor-only prompts, refusals stay at 20% of the set. Everything else is as
in v3: LoRA rank 16, one epoch, learning rate 2e-4, 16-bit.

**Fixed in advance.**

- One recipe and one training run. The 0.6 threshold was set on the already judged
  answers (it keeps 78% of base Gemma's and 35% of v3's; 82% of the base answers it
  keeps were judged correct) and is not tuned again.
- v4 runs where v3 ran: dev, test with the first MiniLM retriever and with BM25, near
  miss, and in-domain (`scripts/pod_v4.sh`).
- The test questions were already used, and v4 was designed after seeing how v3 failed
  on them. No test question or its answer is in the training data, but v4's test numbers
  are not a clean held-out result and the report will say so. The dev questions and the
  two hard tests are in the same position.
- What would count as the fix working: v4's support score and judged wrong-claim rate
  close to base Gemma's, with an answer rate no lower than v3's. What we don't expect:
  v4 beating base Gemma's 25 of 26, since it learns from base Gemma.

## v4: trained on base Gemma's grounded answers (Nov 11–12)

**Pod.** A6000, A40, RTX PRO 4500 and RTX 5090 were all out of stock between the stock
read and the create, on five tries. Created pod `kvjq0uj9hs3u8i` (`legal-qa-v4-distill`):
RTX PRO 6000 Blackwell 96 GB, Secure Cloud, US-NE-1, $2.49/hr. Set up with
`scripts/pod_sync.sh HOST PORT generator` in about 11 minutes. Terminated by Claude after
the results, the v4 adapter and the training data were copied back and checked by
SHA-256 (39 run and judging files, 8 model and data files; `get-pod` then returned "not
found"). About 65 minutes, about $2.70.

**Two script mistakes, neither affecting a result.** `scripts/pod_v4.sh` first put the
evaluation options before the command, so the run stopped after training; fixed and
restarted from the evaluations. The fix left a stale copy of the old steps at the end of
the file, so after the six evaluations it reran the training-set step (from its saved
replies) and the training step (a no-op resume), then stopped before building the
judging sheet. The adapter was unchanged: its file matches the final training checkpoint
byte for byte. The two duplicate run records were deleted on the pod, the script was
repaired, and the judging sheet was built on the Mac.

**Training set** (`unnamed train distill-answers --limit 3000`, about 12 minutes; record
`20261111T191530Z_train-distill-answers`). Base Gemma answered the 2,375 prompts that
show real excerpts:

| Base Gemma's answer | Count |
|---|---|
| Kept as a training target | 892 |
| Refused: the real excerpts didn't answer the question | 755 |
| Dropped: too short | 253 |
| Dropped: cited a distractor | 213 |
| Dropped: a sentence its sources don't support | 180 |
| Dropped: failed the source checks | 63 |
| Dropped: hedged | 16 |
| Dropped: cut off at the length limit | 3 |

Final set: 892 answers and 223 refusals (111 real excerpts that fell short, 112
distractor-only), 1,115 examples, in `data/processed/generator/train-distilled.jsonl`.

**Training** (record `20261111T192156Z_train-generator`). 140 steps in 6 minutes 15
seconds, average loss 0.058 (v3: 1.15). The loss is low because the targets are the
model's own answers: v4 is being held to what it already does when it is grounded, and
taught to refuse otherwise. Adapter: `artifacts/models/generator_v4/`.

**Automatic results** (first MiniLM retriever unless BM25; `rag` and `full` gave the same
counts except where shown):

| Questions | Base Gemma | v3 | v4 |
|---|---|---|---|
| Dev: answered of 17 answerable / declined of 6 | 17 / 6 | 16 / 6 | 16 / 6 |
| Test: answered of 26 answerable / declined of 8 | 26 / 8 | 24 / 8 | 26 / 8 |
| Test, BM25: answered of 26 / declined of 8 | 23 / 8 | 20 / 7 | 22 / 8 |
| Near miss: answered of 26 (refusing is right) | 23 | 21 rag, 19 full | 22 |
| In-domain: declined of 16 (refusing is right) | 10 rag, 11 full | 14 | 13 |
| Source support, test answers (0 to 1) | 0.87 | 0.71 | 0.88 |
| Source support, near-miss answers | 0.88 | 0.44 rag, 0.48 full | 0.88 |

**Judged results** (same AI judge and rules; sheet `artifacts/judging/v4-20261111.csv`,
190 rows, 104 distinct answers, 17 of them word for word the same as an answer already
judged and given the same label; run `20261112T182918Z_eval-score-judgments`):

| Setup (full system) | Correct, of 26 answerable | Wrong-claim rate of answers shown |
|---|---|---|
| Base Gemma, trained retriever | 25 | 4% |
| v3, trained retriever | 13 | 46% |
| **v4, trained retriever** | **25** | **4%** |
| Base Gemma, BM25 | 17 | 26% |
| v3, BM25 | 8 | 62% |
| v4, BM25 | 17 | 23% |
| Base Gemma, near miss | 18 | 22% |
| v3, near miss | 7 | 63% |
| v4, near miss | 18 | 18% |

Dev: base Gemma 15 correct of 17, v4 14. Paired tests on correct answers (exact
McNemar): v4 against v3 with the trained retriever, 12 questions to 0, p < 0.001; on the
near-miss test, 12 to 1, p = 0.003. v4 against base Gemma: no difference anywhere (0 to
0, 1 to 1, 1 to 1, and 0 to 1 on dev). On the in-domain questions v4 gave 3 answers:
2 state law that has since changed (*Casey*, *Chevron*), supported by their sources, and
1 hedges; base Gemma gave 5 or 6 (p = 0.25 and 0.50, not significant).

**What it shows.** The fix worked. Changing only the training targets took the
fine-tuned model from 13 correct answers of 26 back to 25, and its source support from
0.71 to 0.88, which confirms that v3's failure came from training on court paragraphs
whose claims aren't in the excerpts shown. v4 does not beat base Gemma, and wasn't
expected to: it learns from base Gemma's own grounded answers. Where it differs, it
refuses a little more on questions the corpus can't answer (13 of 16 against 10 or 11),
which is too few questions to call a difference.

**Caveats.** The test questions had been used before v4 was designed, so these are not
clean held-out numbers (see the plan above). The judge was the same AI judge that
designed v4; the sheet mixed base Gemma's and v4's answers on the dev questions with the
setup hidden, but the judge knew most of the sheet was v4. The support score and the
answer counts need no judge and tell the same story.

## Trained support check (Nov 14)

**Why.** v4 ties untrained Gemma at 25 of 26 because the test has no headroom with the
trained retriever, so the generator can't show a gain there. The judging found the real
gap elsewhere: the rule-based checks pass an answer whose cited passage doesn't state
the claim. This is a classifier for that, trained and tested on the Mac in about three
minutes (`python scripts/support_check.py`, record `20261114T212945Z_eval-support-check`).

**Features** (`unnamed/verify/support_model.py`), 14 per answer. Per sentence against the
passages it cites: word overlap, word-pair overlap, embedding similarity, and similarity
to the closest single passage sentence; the answer gets the lowest and the mean of each.
Then the number of claim sentences, the share that cite nothing themselves, and four
that compare the question with the cited passages and the answer. Embeddings come from
the trained BGE retriever.

**Data.** 459 judged answers written from sources (347 judged correct), over 50
questions. These rows include the `rag` and `full` copies of the same answer; a question's
answers always stay in the same fold.

**Ranking answers** (AUC: 0.5 is guessing, 1.0 is perfect):

| Method | Uses the judge's labels | AUC |
|---|---|---|
| Embedding similarity, weakest sentence | no | 0.526 |
| Gaussian mixture on unlabeled answers | no | 0.594 |
| Word overlap, weakest sentence | no | 0.621 |
| Logistic regression on made-up pairs | no | 0.621 |
| One-class SVM on supported pairs | no | 0.674 |
| Neural network, 16 hidden units, Adam | yes, cross-validated | 0.649 (0.641 ± 0.012) |
| Kernel SVM (RBF) | yes | 0.660 (0.645 ± 0.028) |
| Linear SVM | yes | 0.711 (0.721 ± 0.007) |
| Logistic regression | yes | 0.731 (0.726 ± 0.011) |

In brackets: mean and standard deviation over five more splits of the questions.

- The two linear models are best. With 459 examples and 14 features, the kernel SVM
  and the network fit the training folds and generalize worse.
- The made-up pairs (a sentence with the passage it cites against the same sentence
  with another passage: 2,194 supported, 4,385 not) are too easy. A model separates
  them almost perfectly (AUC 0.99 held out) and then does no better on real answers
  than word overlap alone. Real wrong claims are on topic and reuse the passage's words.

**As a check.** Logistic regression, chosen beforehand as the simplest, blocking an
answer that scores below 95% of the correct answers in its training folds. Over all
judged answers it blocks 41 of 112 with a wrong claim (37%) and 20 of 347 correct ones
(6%).

| Setup (full system) | Wrong-claim rate | After the check | Correct blocked |
|---|---|---|---|
| v3, trained retriever | 11 of 24 (46%) | 4 of 16 (25%) | 1 |
| v3, near miss | 12 of 19 (63%) | 4 of 10 (40%) | 1 |
| v3, BM25 | 13 of 21 (62%) | 8 of 15 (53%) | 1 |
| Base Gemma, trained retriever | 1 of 26 | 1 of 26 | 0 |
| v4, trained retriever | 1 of 26 | 1 of 25 | 1 |
| Base Gemma, BM25 | 6 of 23 | 6 of 21 | 2 |
| v4, BM25 | 5 of 22 | 5 of 21 | 1 |
| Base Gemma, near miss | 5 of 23 | 5 of 21 | 2 |
| v4, near miss | 4 of 22 | 3 of 20 | 1 |

**What it shows.** The check catches the failure v3 has: claims written from memory
with a real source id. It nearly halves v3's wrong-claim rate for one correct answer
lost. It does not help base Gemma or v4, whose few wrong answers restate a passage
faithfully but apply it to a different question (compelled testimony for a question
about an absent witness). The four question features carry little weight; telling that a
passage doesn't answer the question takes more than similarity.

**Caveats.** The labels are the AI judge's, so the supervised models learn that judge.
The cross-validation holds out questions, not judging sessions. Small numbers: the v3
row is 24 answers.

**In the system.** `verify.support_check.enabled` (off by default) adds it as a fourth
check in `unnamed ask` and the GUI; a blocked answer is reported as `unsupported`. The
model is 2 KB, in `artifacts/models/support_check/`, rebuilt by the script.

## Small students plan (Nov 18, written before the run; not run yet)

**Question.** How small can the answer model be and stay grounded? With the trained
retriever, base Gemma 4 E4B is right on 25 of 26 test questions, which left v4 no room to
show a gain. A smaller untrained model has room: untrained Qwen3-0.6B, tried on the Mac
on one real question, refused it outright.

**Students.** Gemma 4 E2B (inside the proposal), then Qwen3 1.7B and Qwen3 0.6B as the
extension. Gemma 3 1B and 270M were the first choice but are gated behind Google's
license, which needs an account and token we don't put on pods; the Qwen3 models are
Apache 2.0 and ungated.

**Recipe** (`scripts/pod_small.sh`). The v4 recipe, distilled into each student:

1. Teacher: base E4B answers the first 5,000 training prompts (v4 used 3,000); the v4
   filters pick the targets. Small models need more data, so the set is larger.
2. LoRA rank 16, as for v4, for 2 epochs, keeping a checkpoint after each.
3. Dev questions choose the epoch, by a rule fixed in the script: the most
   (answerable questions answered) × (mean source support of the answers shown); ties to
   more unanswerable questions declined, then to the earlier epoch. The test questions
   play no part.
4. Each student untrained and trained, full system, first MiniLM retriever: test,
   near-miss and in-domain questions. Each run records its time per answer.
5. One blind judging sheet of the test-question answers.

**Code changes** for models other than Gemma 4 (tested on the Mac with tiny random
copies of Gemma 4 E4B, Gemma 4 E2B and Qwen3-0.6B, `scripts/smoke_generator.py MODEL`):
the end-of-turn marker comes from the model's chat template (`<|im_end|>` for Qwen),
prompts are rendered with thinking off, LoRA goes on the text model's attention whatever
the module names, cached teacher replies are tied to their exact prompt, and
`train.generator.examples` and `save_each_epoch` are new settings.

**Budget.** $13 left on Runpod. Expected about 1.5 to 2.5 hours, $1.50 on an A6000 or
A40, about $4–5 on an RTX PRO 6000.

**What would count.** A trained student close to E4B's 25 correct, and clearly above
its own untrained score, at a fraction of the size and answer time.

## Round 2 plan (small students, 2026-11-18)

Written before any round 2 run. Why and the literature: report Appendix A.

**Students:** Qwen3 1.7B (the best of round 1) and Qwen3 0.6B (to see whether the gains
reach a model that small). Teacher: base Gemma 4 E4B, as in round 1.

**Three variants per student**, each changing one thing over the last:

- **A. All-layer LoRA.** Round 1's training file, LoRA on every linear layer of the text
  model (attention and MLP) instead of attention only. Rank 16, as before.
- **B. A + on-topic distractors.** A new training file: half of each prompt's distractor
  slots hold the passages most similar to the question (trained MiniLM retriever, other
  cases only); the rest are random, as before. Base E4B answers every prompt that has an
  on-topic passage, including ones with no real excerpt; a prompt like that becomes a
  refusal only if E4B refuses it, and an answer only if E4B's answer passes the v4
  filters. 5,000 rows, the same filters as round 1.
- **C. B + DPO.** The B student answers B's training prompts, sampling at temperature
  0.8. Each reply that fails the v4 filters, or that MiniCheck finds a sentence of
  unsupported, or that answers where E4B refused (or refuses where E4B answered), is a
  rejected answer; E4B's target for the same prompt is the preferred one. One epoch of
  DPO (beta 0.1, LoRA learning rate 5e-5, plus the usual SFT loss on the preferred answer), starting from B's
  adapter, which is also the reference model.

**Choosing.** A and B train 2 epochs, keeping both; the dev questions choose the epoch,
by round 1's rule. C has one epoch. Test, near-miss and in-domain questions are run for
the chosen A, B and C of each student, once.

**Judging.** One blind sheet. The test answers of all six get judged; the near-miss and
in-domain answers of the best variant per student, picked on dev, also get judged.

**MiniCheck** (`lytang/MiniCheck-Flan-T5-Large`) is also scored, before round 2 runs,
as a support check on the 761 answers already judged, against the lexical support and
the trained check (AUC by the AI judge's labels). It is turned on in the system only if
it beats them on the round 1 answers.

**What would count as a gain:** more correct test answers than round 1 (22 of 26 for
Qwen3 1.7B, 12 for 0.6B) with a wrong-claim rate no higher, or a lower wrong-claim rate
with no fewer correct. With 26 questions, only a difference of about 5 or more is likely
to be significant.

**How to run** (two A40 pods; nothing has run yet):

```bash
scripts/pod_sync.sh TEACHER_HOST TEACHER_PORT generator
scripts/pod_sync.sh A_HOST A_PORT generator
# teacher pod: B's file, then Qwen3 1.7B B and C
ssh ... "cd /workspace/project && tmux new -d 'ROLE=teacher bash scripts/pod_round2.sh 2>&1 | tee logs/round2.log'"
# pod A: round 1's file again, A for both students, then Qwen3 0.6B B and C
ssh ... "cd /workspace/project && tmux new -d 'ROLE=a STUDENTS=\"qwen1.7b:Qwen/Qwen3-1.7B qwen0.6b:Qwen/Qwen3-0.6B\" STUDENTS_BC=qwen0.6b:Qwen/Qwen3-0.6B bash scripts/pod_round2.sh 2>&1 | tee logs/round2.log'"
# on the Mac, in the background: hand B's file to pod A, and fetch each pod when done
scripts/pod_round2_watch.sh relay TEACHER_HOST TEACHER_PORT A_HOST A_PORT
scripts/pod_round2_watch.sh fetch TEACHER_HOST TEACHER_PORT
scripts/pod_round2_watch.sh fetch A_HOST A_PORT
```

Checked before any pod: unit tests for each piece, and DPO on Qwen3 0.6B on the Mac
(80 toy pairs: loss fell, pairs ranked right rose from about half to all).

**MiniCheck on the judged answers** (run `20261119T043528Z_eval-minicheck`, on the Mac,
before any round 2 pod). Each answer scored by its weakest cited claim; AUC against the
AI judge's labels:

| Answers | Count | MiniCheck | Lexical support | Trained check (labels) |
|---|---|---|---|---|
| Round 1 | 459 | 0.725 | 0.621 | 0.73 |
| Small models | 303 | 0.655 | 0.665 | – |

At the cut-off that keeps 95% of round 1's correct answers (0.055), it blocks 33 of
round 1's 112 wrong answers for 17 correct ones (the trained check: 41 for 20), and on
the small models 38 of 133 wrong for 20 of 170 correct. MiniCheck's own cut-off, 0.5,
blocks 133 of 517 correct answers. So, by the rule above, MiniCheck is not turned on in
the system: it ties the trained check on round 1 (without needing labels) and doesn't
beat lexical support on the small models, whose errors are mostly a real passage used
for a different question, which a claim-level checker can't see. `train dpo` uses it at
0.055 to reject a student's reply, where a rare false alarm only costs a pair.

**Fixed during the run (2:20 PM Central, before any B training finished).** B's training
file first came out with 202 refusals in 1,627 examples (12%), not the planned 20%. As
in round 1, half the refusals were to come from prompts showing only unrelated passages,
but with on-topic distractors almost every prompt shows one (24 were left). Now the
refusals those prompts can't supply come from prompts whose real or on-topic passages
fell short (base E4B refused them); round 1's file is unchanged by this. Rebuilt from the
saved replies: 1,781 examples, 1,425 answers and 356 refusals (332 that fell short, 24
with only unrelated passages). The teacher's B training was stopped and restarted on it;
pod A had not used the first file. E4B's verdicts on the 4,976 prompts: 1,706 refusals,
1,425 answers kept, 935 cited a distractor, 452 too short, 295 with an unsupported
sentence, 110 failed the source checks, 46 hedged, 7 cut off.

**Round 2 results** (judged; full record in `docs/report/small_models.md`, "Round 2").
Correct of 26 test questions, round 1 → A → B → C: Qwen3 1.7B 22 → 20 → 18 → 17;
Qwen3 0.6B 12 → 16 → 12 → 11. No step is significant (exact McNemar; smallest p 0.13).
By the plan's test for a gain, none of A, B or C is one, except that A cut Qwen3 0.6B's
wrong-claim rate from 48% to 30% with more correct (16 against 12), which meets it, not
significantly. Qwen3 1.7B B did better with the answer's cases removed (14 against 11
correct, 39% against 54% wrong claims). Dev chose epoch 1 for both A's and epoch 2 for
both B's. The pods finished at 4:18 and 4:29 PM Central but sat until about 6:10 PM:
the Mac slept on battery, so the fetch watchers didn't run.

## Merged adapters (Nov 19)

`generation.merge_adapter` (default true) now folds a LoRA adapter into the model's
weights when it loads (PEFT `merge_and_unload`), so answering no longer runs the
adapter's extra matrix products at every generated token. It is skipped for a 4-bit
model, where merging would round the adapter into the quantized weights.

Tested on the Mac (Apple GPU, 16-bit), Qwen3 0.6B with round 2's all-layer B adapter,
six answerable test prompts, greedy, up to 200 new tokens:

| | Seconds per answer | Tokens per second |
|---|---|---|
| Unmerged | 2.16 | 50.5 |
| Merged | 1.64 | 61.0 |

Five of the six answers were identical; the sixth was the same up to character 483,
where the merged model stopped one sentence sooner. Folding the adapter into 16-bit
weights rounds it slightly, which can flip a near-tie between two next tokens.

**Every result reported so far was measured unmerged.** To reproduce one exactly, set
`--set generation.merge_adapter=false`. The GPU speed-up wasn't measured; round 2's
unmerged all-layer adapters were the slowest case (Qwen3 1.7B: 7.5 seconds per answer
against 4.5 for attention-only), so that is where merging should help most.

## Qwen3 4B plan (Nov 19, written before the run)

The same recipe as round 1's students, which is still the best (`docs/report/small_models.md`):
round 1's training file (1,951 examples from base E4B, rebuilt from the saved replies),
LoRA rank 16 on attention only, 2 epochs, the epoch chosen on dev by round 1's rule.
Untrained and trained runs on dev, test, near-miss and in-domain questions, full system,
first MiniLM retriever, adapters not merged (`generation.merge_adapter=false`), so the
numbers compare with round 1. One blind sheet of the test, near-miss and in-domain
answers, judged by the same rules.

The question: does a model twice Qwen3 1.7B's size close the gap to the teacher (E4B,
25 of 26 correct, 4% wrong claims), against round 1's Qwen3 1.7B (22 of 26, 15%)?
Script: `TEACHER=1 STUDENTS=qwen4b:Qwen/Qwen3-4B GEN_EXTRA="--set
generation.merge_adapter=false" bash scripts/pod_small.sh`.

**Qwen3 4B results** (full record in `docs/report/small_models.md`). Correct of 26 test
questions: 16 untrained, 20 trained (p = 0.34), against round 1's Qwen3 1.7B 22
(p = 0.63) and E4B 25 (p = 0.06). Wrong-claim rate 20% (Qwen3 1.7B: 15%). Dev chose
epoch 2. Trained in 42 minutes on an A40; the pod ran 8:14–9:58 PM Central, about $1,
with the Mac held awake and the results fetched within a minute of finishing.

## Retrieval at full scale (Nov 30)

Plan: `docs/corpus-scaling-plan.md`. Recall@10 on the same 5,000 test queries with the
10,000 passages plus LePaRD's next most-quoted, up to all 3,919,280 with text (the pool
digest `95606a7a8f046cc6` was the same on the pod and the Mac). No retraining.

| Passages | BGE + hard negatives | MiniLM (first) | BM25 |
|---|---|---|---|
| 10,000 | 0.449 | 0.360 | 0.262 |
| 100,000 | 0.215 | 0.158 | 0.116 |
| 1,000,000 | 0.085 | 0.059 | 0.046 |
| 3,919,280 | 0.054 | 0.038 | 0.033 |

Recall@1 at 3.9M: BGE 0.008, MiniLM 0.005, BM25 0.005. Counting identical-text passages
as hits: BGE 0.458 / 0.218 / 0.092 / 0.060. Run records:
`20261130T181529Z_eval-retrieval-scale` (dense, A40) and
`20261130T192032Z_eval-retrieval-scale` (BM25, Mac).

How it went:
- One A40 pod, 9:02 AM to 12:31 PM Central, about $2. Citation counting took 5 minutes;
  BGE encoding ran at about 800 passages a second (80 minutes); MiniLM was much faster.
- Setup pulled torch 2.15 beside the image's torchvision 0.19 and transformers failed to
  import. `pod_prepare.sh` now removes torchvision when it can't be imported.
- The first full run crashed after BGE (a config path passed where a string was
  expected); fixed, rerun reused the saved vectors.
- The baseline BM25 (pure-Python `rank_bm25`) ran over 40 minutes at 100,000 passages
  without finishing, so BM25 moved to the Mac as a sparse matrix (`SparseBm25`), tested
  to give the same rankings and scores; it reproduced 0.091 / 0.207 / 0.262 at 10,000 and
  took 192 s for 5,000 queries at 3.9M.
- A streaming log monitor stalled silently once; polling once a minute was reliable.
