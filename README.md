# Unnamed *(working title — a real name is pending)*

Legal question answering that refuses to hallucinate. CSI-5328 final project.

> **This is a research prototype. Nothing it produces is legal advice.**
> Every citation must be verified against the primary source before any reliance.

## What it does

The system finds real passages, answers only from them, and refuses when the evidence is
missing. The proposal is in [docs/proposal/](docs/proposal/).

![Pipeline](docs/figures/pipeline.png)

![Training](docs/figures/training.png)

The figures are TikZ (`docs/figures/*.tex`); rebuild with `pdflatex` and
`pdftoppm -r 300 -png -singlefile`.

- **Retriever** — BGE base, fine-tuned on LePaRD (200,000 citing pairs plus close-but-wrong
  passages) to find the passage a judge cited. Returns the top 10 of 35,338 passages.
- **Database (2026)** — LePaRD's 10,000 most-cited passages (to 2016) plus 25,338 passages
  from 529 Supreme Court opinions (Nov 2018 to Nov 2026), and a list of 293 overruled cases.
- **Gemma 4 E4B (v4)** — LoRA-trained on base Gemma's own answers that stayed grounded
  (1,115 examples); answers only from the retrieved passages, citing their ids, or refuses.
- **Source checks** — deterministic: every cited passage id, reporter citation, case name and
  quotation must be in the retrieved text, and no cited passage may come from an overruled
  case. An answer that fails any check is not shown.

The checks prove a source is real and was retrieved, not that the answer is right.

## Evaluation

- **Test set** — 57 plain-language legal questions of our own (43 answerable, 14
  unanswerable), split once into dev and test.
- **Hard tests** — the same questions with unrelated sources, or with the cases that answer
  them removed; and 16 federal questions the corpus can't answer
  (`data/eval/questions_indomain.jsonl`).
- **Baselines** — Gemma with no retrieval, standard Gemma with retrieval, and BM25 search.
- **Metrics** — fake-citation rate, wrong-claim rate, refusal rate, and Recall@10, with and
  without training and checks, each with a 95% interval.

## Languages and tools

The models and backend are **Python**. The GUI is **TypeScript** with React.

| Part | Tools |
|---|---|
| Training | PyTorch, sentence-transformers, Transformers, PEFT |
| Search | exact dense search (NumPy), rank-bm25 |
| Backend | FastAPI |
| GUI | TypeScript, React, Vite |
| Storage | SQLite, configured with YAML |

## Project layout

```text
config/             default.yaml and experiment overlays
data/
  raw/              downloaded LePaRD and CLERC (not in git)
  processed/        prepared training data (not in git)
  eval/             our hand-written test questions
docs/
  proposal/         project proposal
  report/           final report
  presentation/     final presentation
frontend/           React GUI
scripts/            one-off runs: downloads, training, experiments
src/unnamed/
  data/             dataset loaders and preparation
  train/            retriever and Gemma training
  rag/              retrieval, prompts, generation
  verify/           citation and quote checks
  eval/             metrics, intervals, judge agreement, and the question split
  api/              FastAPI backend for the GUI
  cli.py            command-line entry point
tests/              automated tests
artifacts/
  models/           trained models (not in git)
  vectors/          cached passage vectors (not in git)
  runs/             experiment results, used for the report
```

## Status

Everything in the pipeline is built, every experiment has run, and every answer has
been judged: data loading, BM25 and the trained retrievers, Gemma training (v1–v3), the
source checks, the answer experiments, the three hard tests, and the report tables.

The headline: with the trained retriever, untrained Gemma answered 25 of 26 answerable
test questions correctly. Our first fine-tuned versions (v1–v3), trained on court
paragraphs, got worse: v3 answered 13 correctly, because it learned to attach a real
source id to claims its sources don't contain. v4, trained instead on base Gemma's own
answers that pass the checks and are supported by their sources, is back to 25 of 26
and refuses slightly more questions the corpus can't answer. Passing the source checks
did not make an answer right; training on grounded targets did matter.

A fourth, trained check goes after what the rules miss: a small classifier that scores
whether an answer says what its cited passages say. It nearly halves v3's wrong-claim
rate (46% to 25%) for one correct answer lost, and does nothing for base Gemma or v4,
whose rare errors apply a faithful passage to the wrong question.

The answers were judged by an AI model (Claude), not by us
(`docs/report/judging_notes.md`). Left to do, all by hand:

- Judge a sample ourselves and report agreement with the AI judge (commands in
  `docs/report/judging_notes.md`), then fill in the report's last **[TODO]** items.
- Review and approve the 16 in-domain questions in `data/eval/questions_indomain.jsonl`.
- Fill in and rehearse the presentation (`docs/presentation/README.md`).

## Setup

Python 3.10 or newer and Node 22. Train on the CUDA machine.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[embed,api,rag,dev]'
.venv/bin/unnamed init
.venv/bin/unnamed doctor
.venv/bin/unnamed data download --opinions
.venv/bin/unnamed data load
.venv/bin/python -m pytest
```

## Train

Check the scripts on any machine, in about a minute:

```bash
.venv/bin/python scripts/smoke_generator.py
```

Try the retriever at small scale on a Mac:

```bash
.venv/bin/unnamed -e config/experiments/mac_small.yaml train prepare-retriever
.venv/bin/unnamed -e config/experiments/mac_small.yaml train retriever
.venv/bin/unnamed -e config/experiments/mac_small.yaml eval retrieval
```

On a GPU pod, `scripts/pod_sync.sh HOST PORT train` sets everything up, then
`scripts/pod_train.sh` starts both runs (settings in `config/experiments/a40.yaml`). By hand:

```bash
.venv/bin/unnamed data download --full
.venv/bin/unnamed data load
.venv/bin/unnamed train prepare-retriever
.venv/bin/unnamed train retriever
.venv/bin/unnamed eval retrieval
.venv/bin/unnamed train prepare-generator
.venv/bin/unnamed train generator
```

That trains on court paragraphs (v1–v3). v4 trains on base Gemma's own answers, kept only
when their sources support them. On a pod set up with
`scripts/pod_sync.sh HOST PORT generator`, this builds the training set, trains v4, and
runs it on every question set, in about an hour:

```bash
cd /workspace/project && tmux new -s v4 "bash scripts/pod_v4.sh 2>&1 | tee logs/v4.log"
```

## Run the GUI

In one terminal:

```bash
.venv/bin/unnamed serve
```

In another:

```bash
cd frontend && npm install && npm run dev
```

Then open http://localhost:5173.

## Answer questions

Run compressed Gemma on a Mac (about 5 GB, untrained), then ask from another terminal:

```bash
llama-server -m artifacts/models/gguf/gemma-4-E4B_q4_0-it.gguf -c 8192 -ngl 99 --port 8081
```

```bash
.venv/bin/unnamed -e config/experiments/local_server.yaml ask "What is hearsay?"
```

For a remote machine, change `server_url` in that file. To answer through the GUI, add the
same `-e` option to `unnamed serve`. The baselines are `--no-retrieval` and `--no-checks`.

## Write the test questions

A draft set of 57 questions, with the cases that answer each, is in
`data/eval/draft_questions.jsonl` (readable version: `data/eval/draft_questions.md`).
Review it, then copy the approved lines into `data/eval/questions.jsonl`, or write your own:

Type questions one at a time. For each, the helper shows the cases BM25 and the trained
retriever find, and you pick the ones that answer it, type `none` if no case here can,
or `find NAME` to look a case up by name:

```bash
.venv/bin/unnamed eval add-questions
```

Check the set for mistakes, then split it into dev and test once it's final:

```bash
.venv/bin/unnamed eval check-questions
```

```bash
.venv/bin/unnamed eval split-gold
```

## Run the experiments on a GPU pod

From the Mac, send the code, trained models, and questions to the pod, using the address
and port from the pod's "SSH over exposed TCP" line. This also sets the pod up:

```bash
scripts/pod_sync.sh HOST PORT
```

On the pod, run every experiment, about an hour on an A40. It chooses the Gemma version on
the dev questions, answers the test questions with base Gemma and that version using each
retriever, and builds one blind judging sheet:

```bash
cd /workspace/project && tmux new -s exp "bash scripts/pod_experiments.sh 2>&1 | tee logs/experiments.log"
```

Then the hard tests, about 40 minutes more: each answerable question with the cases that
answer it removed from its sources, and the in-domain questions the corpus can't answer.
They build their own judging sheet:

```bash
cd /workspace/project && bash scripts/pod_hard_test.sh 2>&1 | tee logs/hard_test.log
```

Back on the Mac, copy the results home, and only then stop the pod:

```bash
scripts/pod_fetch.sh HOST PORT
```

## Report tables

Every result table in the report comes from the run records:

```bash
.venv/bin/python scripts/report_tables.py
```

It writes `docs/report/results.md`. The report draft is `docs/report/report.md`.

## Test the source checks

Plant invented citations, short forms, case names, and altered quotes among 3,000 sets of
real passages, and count what the checks catch and wrongly reject:

```bash
.venv/bin/python scripts/stress_checks.py
```

## Train the support check

Train the classifier that scores whether an answer says what its cited passages say,
compare it with the alternatives, and measure what blocking on it does. About three
minutes on a Mac; needs the judged sheets:

```bash
.venv/bin/python scripts/support_check.py
```

To use it as a fourth check when answering, set `verify.support_check.enabled: true`.

## Score answers

Judge a sheet using [docs/judging.md](docs/judging.md), one answer at a time. It saves as
you go, and an answer that appears on several rows is judged once:

```bash
.venv/bin/unnamed eval judge artifacts/judging/sheet-DATE.csv --judge YOUR-INITIALS
```

Each judge first labels the same answers in their own copy of the sheet (add
`--limit 10`); measure how often you agree (Cohen's kappa):

```bash
.venv/bin/unnamed eval agreement sheet-A.csv sheet-B.csv
```

Then score the finished sheets into one run record:

```bash
.venv/bin/unnamed eval score-judgments artifacts/judging/sheet-DATE.csv artifacts/judging/hard-DATE.csv
```

To score one setup by hand instead, for example compressed Gemma on a Mac:

```bash
.venv/bin/unnamed -e config/experiments/local_server.yaml eval generation --label untrained
```

## Run in a container

Needs Docker running. This builds the GUI and serves it with the backend:

```bash
docker compose up --build
```

Then open http://localhost:8000. `data/`, `artifacts/`, and `config/` stay on your machine and
are shared with the container. The image holds only the GUI and backend, so training still runs
outside it, on the CUDA machine.

To answer questions from the container, with a model server running on the host:

```bash
UNNAMED_OVERLAY=config/experiments/docker_server.yaml docker compose up --build
```
