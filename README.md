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
        CAP["Case Law Access Project<br/>bulk data"]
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
    CAP --> FETCH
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

