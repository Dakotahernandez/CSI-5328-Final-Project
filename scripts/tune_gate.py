"""Pick the relevance gate's threshold from the dev questions only (2026-12-01).

For every dev question, retrieve the usual top passages and score each with the
cross-encoder. A passage is "gold" when its case is one the question lists as relevant.
Prints, for a range of thresholds, how many answerable questions keep at least one gold
passage, how many non-gold passages are dropped, and how many unanswerable questions are
left with no passages (and so refused). Writes the table to artifacts/gate_tuning.json.

    .venv/bin/python scripts/tune_gate.py -e config/experiments/corpus2026.yaml [--set ...]
"""

import json
import sys
from pathlib import Path

from unnamed import db as db_module
from unnamed.cli import _parse_overrides, _retrieve_for
from unnamed.config import load_config
from unnamed.eval.gold import is_answerable, load_questions
from unnamed.rag.rerank import RelevanceGate

args = sys.argv[1:]
overlay = args[args.index("-e") + 1] if "-e" in args else None
sets = [args[i + 1] for i, a in enumerate(args) if a == "--set"]
cfg = load_config(None, overlay, _parse_overrides(sets) or None)
model = cfg.retrieval.rerank_model or "BAAI/bge-reranker-v2-m3"
cfg = cfg.model_copy(update={"retrieval": cfg.retrieval.model_copy(update={"rerank_model": None})})
questions = load_questions("data/eval/questions_iter_dev.jsonl", "dev")
gate = RelevanceGate(model, 0.0)
rows = []
with db_module.session(cfg.paths.database, read_only=True) as conn:
    retrieve = _retrieve_for(cfg, conn)
    for q in questions:
        results = retrieve(q["question"])
        scores = gate.scores(q["question"], results)
        gold = set(q.get("relevant_case_ids") or [])
        rows.append({"id": q["id"], "answerable": is_answerable(q),
                     "passages": [{"score": s, "gold": r.case.case_id in gold}
                                  for s, r in zip(scores, results)]})
table = []
for t in [x / 100 for x in range(0, 100, 5)]:
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    keep_gold = sum(any(p["gold"] and p["score"] >= t for p in r["passages"]) for r in ans)
    nongold = [p for r in rows for p in r["passages"] if not p["gold"]]
    dropped = sum(p["score"] < t for p in nongold)
    un_empty = sum(all(p["score"] < t for p in r["passages"]) for r in un)
    ans_empty = sum(all(p["score"] < t for p in r["passages"]) for r in ans)
    table.append({"threshold": t, "answerable_keep_gold": keep_gold, "answerable": len(ans),
                  "answerable_left_empty": ans_empty, "nongold_dropped": dropped,
                  "nongold": len(nongold), "unanswerable_left_empty": un_empty,
                  "unanswerable": len(un)})
    print(table[-1])
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/gate_tuning.json").write_text(json.dumps({"model": model, "rows": rows, "table": table}, indent=1))
