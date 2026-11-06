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

**Citation and quote checks**, stress-tested on 3,000 sets of 10 real passages:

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
