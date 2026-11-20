"""Pick the epoch on dev questions, by the rule fixed before round 1 ran.

The epoch whose full-system answers give the most grounded answering: (share of
answerable questions answered) x (mean source support of the answers shown); ties go to
more unanswerable questions declined, then to the earlier epoch.

    python scripts/choose_epoch.py LABEL_E1 ADAPTER_E1 LABEL_E2 ADAPTER_E2
Prints "e1 ADAPTER" or "e2 ADAPTER".
"""

import json
import sys
from pathlib import Path
from statistics import mean

from unnamed.config import load_config
from unnamed.verify.support import answer_support

label_1, adapter_1, label_2, adapter_2 = sys.argv[1:]
pattern = load_config().verify.citation_markers.pattern
latest = {}
for path in sorted(Path("artifacts/runs").glob("*eval-generation.json")):
    results = json.loads(path.read_text())["results"]
    if results["label"] in (label_1, label_2):
        latest[results["label"]] = results
scores = []
for epoch, label, adapter in (("e1", label_1, adapter_1), ("e2", label_2, adapter_2)):
    results = latest[label]
    full = results["summary"]["full"]
    shown = [i for i in results["items"] if i["status"] == "answered"]
    support = mean(
        answer_support(
            i["answer"], {s["passage_id"]: s["text"] for s in i["sources"]}, pattern
        ).mean or 0
        for i in shown
    ) if shown else 0.0
    score = ((full["answered_when_answerable"] or 0) * support,
             full["declined_when_unanswerable"] or 0, -int(epoch[1]))
    print(f"{label}: answered {full['answered_when_answerable']}, support {support:.2f}, "
          f"declined {full['declined_when_unanswerable']}", file=sys.stderr)
    scores.append((score, epoch, adapter))
best = max(scores)
print(f"{best[1]} {best[2]}")
