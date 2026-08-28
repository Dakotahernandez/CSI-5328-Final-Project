# Experiment overlays

Each file here is a **sparse** overlay deep-merged on top of `config/default.yaml`.
State only the values the arm changes — everything else is inherited.

```bash
unnamed eval retrieval --experiment config/experiments/embed_bge.yaml
```

The resolved config is snapshotted into every `artifacts/runs/*.json`, so an
ablation table can be rebuilt from the run records alone (spec §7, §9.3).

| File | Ablation | Arm |
|---|---|---|
| `embed_bge.yaml` | #1 embedding model | BGE-base instead of MiniLM |
| `embed_legalbert.yaml` | #1 embedding model | Legal-BERT instead of MiniLM |
| `retrieval_dense_only.yaml` | #2 retrieval mode | dense only |
| `retrieval_bm25_only.yaml` | #2 retrieval mode | BM25 only |
| `rerank_off.yaml` | #3 reranking | cross-encoder disabled |
| `chunk_256.yaml` / `chunk_1024.yaml` | #4 chunk size | 256 / 1024 tokens |
| `cluster_pca50.yaml` | #6 dimensionality reduction | PCA to 50 dims |
| `nli_deberta.yaml` | fact-checker | DeBERTa-NLI (184M) instead of MiniCheck (780M) |
