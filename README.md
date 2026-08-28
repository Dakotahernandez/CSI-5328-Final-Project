# Unnamed *(working title — a real name is pending)*

Semantic case-law analysis and retrieval engine for legal research.
CSI-5328 final project.

> **This is a research prototype. Nothing it produces is legal advice.**
> Every citation must be verified against the primary source before any reliance.

## What it does

Ingests U.S. court opinions, embeds them, and exposes three capabilities:

1. **Grounded Q&A (RAG)** — answers legal questions using only retrieved opinions, with inline
   citations and a refusal gate when retrieval is weak.
2. **Doctrinal clustering** — unsupervised grouping of cases by subject matter (k-means and
   GMM-EM), with cluster labeling and a 2-D projection.
3. **Citation graph + conflict analysis** — directed citation graph with influence metrics, plus
   candidate precedent conflicts *for human review*.

A logistic-regression / SVM classification baseline benchmarks embedding quality.

## Architecture

```mermaid
flowchart TB
    subgraph Sources["Data Sources"]
        CL["CourtListener API"]
        BULK["CourtListener bulk export<br/>+ bundled seed corpus"]
    end

    subgraph Ingest["1 — Ingest Layer"]
        FETCH["Fetcher<br/>rate-limited, resumable"]
        PARSE["Parser<br/>extract metadata + body"]
        CLEAN["Cleaner<br/>normalize, dedupe, strip boilerplate"]
        CITE["Citation Extractor<br/>regex + eyecite"]
    end

    subgraph Store["2 — Storage Layer"]
        DB[("SQLite<br/>cases, chunks, citations")]
        MAN[("Build Manifest<br/>content hashes")]
        VEC[("FAISS Index<br/>vectors + id map")]
    end

    subgraph Embed["3 — Embedding Layer"]
        CHUNK["Chunker<br/>section-aware splitting"]
        EMB["Embedder<br/>sentence-transformers"]
        IDX["Index Builder<br/>FAISS HNSW/IVF"]
    end

    subgraph Analyze["4 — Analysis Layer"]
        CLUST["Clustering<br/>k-means / GMM-EM"]
        GRAPH["Citation Graph<br/>networkx"]
        CONF["Conflict Detection"]
        CLS["Classifier<br/>LogReg / SVM"]
    end

    subgraph Serve["5 — Retrieval + Generation"]
        RET["Retriever<br/>dense + BM25 hybrid"]
        RR["Reranker<br/>cross-encoder · 22M"]
        GATE{"Refusal gate<br/>top score ≥ threshold?"}
        GEN["Generator<br/>Qwen2.5-3B-Instruct"]
        REF["Refusal<br/>no answer generated"]
    end

    subgraph Verify["6 — Verification Layer"]
        CVAL["Citation Validator<br/>markers ∈ context · deterministic"]
        NLI["NLI Fact-Checker<br/>MiniCheck-Flan-T5 · 780M<br/>or DeBERTa-MNLI · 184M"]
        JUDGE["LLM Judge<br/>sampled · report only"]
    end

    subgraph Iface["7 — Interface"]
        CLI["CLI"]
        UI["Streamlit UI"]
    end

    CL --> FETCH
    BULK --> FETCH
    FETCH --> PARSE --> CLEAN --> DB
    CLEAN --> CITE --> DB

    DB --> CHUNK --> EMB --> IDX --> VEC
    EMB -.writes.-> MAN
    MAN -.skip unchanged.-> EMB

    VEC --> CLUST
    VEC --> CLS
    DB --> GRAPH --> CONF

    VEC --> RET
    DB --> RET
    RET --> RR --> GATE
    GATE -->|below| REF
    GATE -->|pass| GEN

    GEN --> CVAL --> NLI
    NLI -.sampled.-> JUDGE
    NLI -.shared model.-> CONF

    NLI --> CLI
    REF --> CLI
    JUDGE -.-> CLI

    CLUST --> CLI
    GRAPH --> CLI
    CONF --> CLI
    CLS --> CLI
    CLI --> UI
```

### What each piece does

**Data sources**
- **CourtListener API** — live REST API for U.S. court opinions. The primary source.
- **CourtListener bulk export** — quarterly bulk files; fallback when the API rate-limits.
- **Seed corpus** — ~1,000 bundled opinions so everything below runs with zero network access.

**1 — Ingest Layer** *(P1)*
- **Fetcher** — pulls opinions once, caches the raw response, and on later runs asks the
  API only for what is new.
- **Parser** — extracts metadata and the opinion body from raw HTML/JSON.
- **Cleaner** — normalizes text, strips boilerplate, drops near-duplicates.
- **Citation Extractor** — finds citations in the text and links them to cases in the corpus.

**2 — Storage Layer**
- **SQLite** — all text and metadata: cases, chunks, citations, labels.
- **Build Manifest** — records which chunks are already embedded, so reruns skip them.
- **FAISS Index** — the searchable vectors, plus the row-id → chunk-id map.

**3 — Embedding Layer** *(P2)*
- **Chunker** — splits each opinion into ~512-token passages at section boundaries.
- **Embedder** — turns each chunk into a vector that captures its meaning.
- **Index Builder** — loads those vectors into FAISS for fast nearest-neighbour search.

**4 — Analysis Layer** *(P6–P8)*
- **Clustering** — groups cases by subject matter with no labels needed.
- **Citation Graph** — who cites whom; ranks influential precedent by PageRank.
- **Conflict Detection** — flags case pairs that may treat the same authority differently.
- **Classifier** — predicts a case's subject area from its vector; benchmarks embedding quality.

**5 — Retrieval + Generation** *(P4–P5)*
- **Retriever** — finds candidate passages two ways: by meaning (vectors) and by keyword (BM25).
- **Reranker** — re-scores the top candidates with a slower, more accurate model. Cuts 50 → 8.
- **Refusal gate** — if the best passage still scores too low, stop rather than guess.
- **Generator** — writes the answer using only the retrieved passages.
- **Refusal** — the honest "not enough here to answer" output.

**6 — Verification Layer** *(P5)*
- **Citation Validator** — checks every `[case_id]` the model emitted actually appears in the context.
- **NLI Fact-Checker** — checks each sentence is genuinely supported by the passage it cites.
- **LLM Judge** — second opinion on a sample. For the report only, never in the answer path.

**7 — Interface** *(P9)*
- **CLI** — every command; `--json` output is what the UI and the eval scripts read.
- **Streamlit UI** — three tabs: Ask, Clusters, Graph.

**Arrows**
- **Solid** — the normal data path.
- **Dotted** — side channels: manifest writes and skips, sampled judging, a model shared across layers.

### Three things the picture is saying

**Nothing reaches the user unverified.** Layer 6 is a cascade ordered by cost — free
deterministic checks first, a small classifier second, an LLM judge only on a sample.
Keeping faithfulness in a classifier rather than an LLM judge is what makes the
reported numbers reproducible.

**Refusing is a feature.** The gate in layer 5 has its own path to the user. A system
that always answers is not better than one that admits when the corpus does not cover
the question.

**Two granularities.** Retrieval works on **chunks**; clustering and classification work
on **cases**. See [docs/VECTORIZATION.md](docs/VECTORIZATION.md) for how case vectors
are derived, and [docs/MODELS.md](docs/MODELS.md) for every model named above.

**The API is touched once, never at query time.** Notice that no arrow runs from the data
sources into layers 4–7. The corpus is fetched, cached to disk, stored in SQLite, and
embedded once; everything after that reads local state. Three independent layers of
skipping enforce it:

| Layer | Mechanism | Effect on a re-run |
|---|---|---|
| Fetch | `ingest_state` watermark per (source, court) | Asks the API only for opinions newer than the last run |
| Cache | raw JSON under `data/raw/`, never mutated | A cached case is never re-fetched, even in `mode: full` |
| Embed | content-addressed manifest (`chunk_hash`) | Unchanged text embeds zero chunks |

Court opinions are immutable once published, so the raw cache never expires. Running
`unnamed ingest` twice in a row should make **no API calls at all** beyond the first
page needed to confirm nothing is new.

#