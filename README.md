# Unnamed *(working title — a real name is pending)*

Legal question answering that refuses to hallucinate. CSI-5328 final project.

> **This is a research prototype. Nothing it produces is legal advice.**
> Every citation must be verified against the primary source before any reliance.

## What it does

The system finds real passages, answers only from them, and refuses when the evidence is
missing. The proposal is in [docs/proposal/](docs/proposal/).

```mermaid
flowchart LR
    Q["Question"] --> R["Find passages<br/>trained retriever"]
    R --> G["Write answer<br/>trained Gemma 4"]
    G --> C["Check sources<br/>citations and quotes"]
    C --> A["Result<br/>answer or refusal"]
    L[("LePaRD")] -.trains.-> R
    K[("CLERC")] -.trains.-> G
```

- **Retriever** — fine-tuned on LePaRD to find the passage a judge cited.
- **Gemma 4** — trained on CLERC to answer from passages, and to refuse when the right passage
  is missing.
- **Source checks** — deterministic; reject any citation or quote not in the retrieved text.

## Evaluation

- **Test set** — 50 plain-language legal questions of our own, some unanswerable.
- **Baselines** — Gemma with no retrieval, standard Gemma with retrieval, and BM25 search.
- **Metrics** — fake-citation rate, wrong-claim rate, refusal rate, and Recall@10, with and
  without training and checks.

## Languages and tools

The models and backend are **Python**. The GUI is **TypeScript** with React.

| Part | Tools |
|---|---|
| Training | PyTorch, sentence-transformers, Transformers, PEFT |
| Search | FAISS, rank-bm25 |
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
  embed/            chunking, embedding, FAISS index
  rag/              retrieval, prompts, generation
  verify/           citation and quote checks
  eval/             metrics and the question split
  api/              FastAPI backend for the GUI
  cli.py            command-line entry point
tests/              automated tests
artifacts/
  models/           trained models (not in git)
  vectors/          search indexes (not in git)
  runs/             experiment results, used for the report
```

## Status

Built: `init`, `doctor`, `config`, `eval split-gold`, `serve`, the GUI shell, `data download`, `data load`, BM25 search,
and whole-case lookup. The GUI can search with BM25 but can't answer until the models are in place. The other commands exit with a "not
implemented yet" notice until they are written.

## Setup

Python 3.10 or newer and Node 22. Train on the CUDA machine.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[api,rag,dev]'
.venv/bin/unnamed init
.venv/bin/unnamed doctor
.venv/bin/unnamed data download
.venv/bin/unnamed data load
.venv/bin/python -m pytest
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

## Run in a container

Needs Docker running. This builds the GUI and serves it with the backend:

```bash
docker compose up --build
```

Then open http://localhost:8000. `data/`, `artifacts/`, and `config/` stay on your machine and
are shared with the container. The image holds only the GUI and backend, so training still runs
outside it, on the CUDA machine.
