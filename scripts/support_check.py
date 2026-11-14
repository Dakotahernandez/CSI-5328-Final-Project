"""Train and test the support check: does an answer say what its cited passages say?

Usage: python scripts/support_check.py
Needs the judged sheets in artifacts/judging/, the run records they came from, and
data/processed/generator/train-distilled.jsonl. Runs on a laptop in a few minutes.

Two ways to learn it, kept apart:

1. Without the judge's labels. Sentence and passage pairs are made automatically from
   base Gemma's filtered training answers: a sentence with the passage it cites is
   supported, and the same sentence with a different passage is not. A logistic
   regression and a one-class SVM learn from those; a two-part Gaussian mixture learns
   from unlabeled answers alone. All are then tested on every judged answer.
2. With the judge's labels. Logistic regression, linear and kernel SVMs, and a small
   neural network learn "judged correct" from each answer's features. They are tested by
   cross-validation with all answers to one question held out together, so a model never
   scores an answer to a question it trained on.

The check itself is the logistic regression from (2), chosen before looking at results
because it is the simplest. It blocks an answer that scores below 95% of the correct
answers it trained on, so about 1 correct answer in 20 is the price of the check.
Writes a run record and artifacts/models/support_check/.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM

from unnamed.config import load_config
from unnamed.rag.retriever import dense_model_name
from unnamed.runs import save_run
from unnamed.verify.support import claims
from unnamed.verify.support_model import (
    ANSWER_FEATURES,
    SENTENCE_FEATURES,
    Embeddings,
    answer_features,
    pair_features,
)

csv.field_size_limit(10**8)
# The check blocks an answer scoring below this share of the correct training answers.
KEEP_CORRECT = 0.95
_SOURCE = re.compile(r"(?:^|\n\n)(?=\[\d+_\d+\] )")
_HEADING = re.compile(r"\d+\s+[A-Z][\w.' ]*\s+\d+$| v\. ")


def prompt_passages(prompt: str) -> dict[str, str]:
    """Passage id to text, from a training prompt. A first line that is a case name or
    citation is a heading, not part of the passage."""
    body = prompt.split("Sources:\n", 1)[1].rsplit("\n\nLegal question or context:", 1)[0]
    passages: dict[str, str] = {}
    for block in _SOURCE.split(body):
        match = re.match(r"\[(\d+_\d+)\] (.*)", block, re.S)
        if not match:
            continue
        first, _, rest = match[2].partition("\n")
        heading = rest and len(first) < 200 and _HEADING.search(first)
        passages[match[1]] = rest if heading else match[2]
    return passages


def training_pairs(path: Path, pattern: str, embeddings: Embeddings, seed: int):
    """Sentence features and labels, made without a judge.

    Supported: a sentence of a kept answer with the passages it cites. Unsupported: the
    same sentence with another passage from its prompt (easy), and with the passage
    closest to the one it cites among all the others (hard: on topic, wrong passage).
    """
    rng = random.Random(seed)
    examples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["answerable"]:
                examples.append((prompt_passages(row["prompt"]), row["completion"]))
    pool = sorted({text for passages, _ in examples for text in passages.values()})
    embeddings.add(pool)
    matrix = np.stack([embeddings[text] for text in pool])
    position = {text: index for index, text in enumerate(pool)}

    features: list[list[float]] = []
    labels: list[int] = []
    groups: list[int] = []
    for number, (passages, answer) in enumerate(examples):
        for sentence, cited in claims(answer, passages, pattern):
            if not cited:
                continue
            own = [passages[source] for source in cited]
            features.append(pair_features(sentence, own, embeddings))
            labels.append(1)
            others = [text for source, text in passages.items() if source not in cited]
            if others:
                features.append(pair_features(sentence, [rng.choice(others)], embeddings))
                labels.append(0)
            scores = matrix @ embeddings[own[0]]
            for index in np.argsort(-scores)[:10]:
                if pool[index] not in passages.values():
                    features.append(pair_features(sentence, [pool[index]], embeddings))
                    labels.append(0)
                    break
            groups += [number] * (len(labels) - len(groups))
    del position
    return np.array(features), np.array(labels), np.array(groups)


def judged_answers(pattern: str, embeddings: Embeddings) -> list[dict[str, Any]]:
    """Every judged answer that was written from sources, with its features."""
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(Path("artifacts/runs").glob("*eval-generation.json")):
        results = json.loads(path.read_text(encoding="utf-8"))["results"]
        for item in results["items"]:
            runs[(f"{results['label']}/{item['arm']}", item["question_id"])] = item
    answers = []
    for sheet in sorted(Path("artifacts/judging").glob("*.csv")):
        key = json.loads(sheet.with_suffix(".key.json").read_text(encoding="utf-8"))
        with sheet.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                setup, question_id = key[row["item"]]["arm"], key[row["item"]]["question_id"]
                item = runs[(setup, question_id)]
                if item["arm"] == "alone" or not row["judgment"]:
                    continue
                passages = {s["passage_id"]: s["text"] for s in item["sources"]}
                found = answer_features(
                    item["question"], item["answer"], passages, pattern, embeddings
                )
                if found is None:
                    rows = np.zeros((1, len(SENTENCE_FEATURES)))
                    summary = np.zeros(len(ANSWER_FEATURES))
                    summary[ANSWER_FEATURES.index("uncited_share")] = 1.0
                else:
                    rows, summary = found
                answers.append(
                    {
                        "setup": setup,
                        "question_id": question_id,
                        "correct": int(row["judgment"] == "correct"),
                        "sentences": rows,
                        "features": summary,
                    }
                )
    return answers


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    return round(float(roc_auc_score(labels, scores)), 3)


def main() -> None:
    cfg = load_config()
    pattern = cfg.verify.citation_markers.pattern
    from sentence_transformers import SentenceTransformer

    encoder_name = dense_model_name(cfg)
    model = SentenceTransformer(encoder_name)
    embeddings = Embeddings(
        lambda texts: model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
    )

    answers = judged_answers(pattern, embeddings)
    x = np.stack([a["features"] for a in answers])
    y = np.array([a["correct"] for a in answers])
    groups = np.array([a["question_id"] for a in answers])
    print(f"{len(answers)} judged answers, {int(y.sum())} judged correct, "
          f"{len(set(groups))} questions")

    # 1. Without the judge's labels.
    pairs_x, pairs_y, pair_groups = training_pairs(
        cfg.paths.data_processed / "generator" / "train-distilled.jsonl",
        pattern, embeddings, cfg.seed,
    )
    held_out = pair_groups % 5 == 0
    weak = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    weak.fit(pairs_x[~held_out], pairs_y[~held_out])
    one_class = make_pipeline(StandardScaler(), OneClassSVM(gamma="scale", nu=0.1))
    one_class.fit(pairs_x[~held_out & (pairs_y == 1)])
    mixture = GaussianMixture(n_components=2, random_state=cfg.seed).fit(x[:, :4])
    grounded = int(np.argmax(mixture.means_[:, 0]))
    label_free = {
        "Word overlap, weakest sentence (no training)": x[:, 0],
        "Embedding similarity, weakest sentence (no training)": x[:, 2],
        "Logistic regression on made-up pairs, weakest sentence": np.array(
            [weak.predict_proba(a["sentences"])[:, 1].min() for a in answers]
        ),
        "One-class SVM on supported pairs, weakest sentence": np.array(
            [one_class.decision_function(a["sentences"]).min() for a in answers]
        ),
        "Gaussian mixture on unlabeled answers": mixture.predict_proba(x[:, :4])[:, grounded],
    }
    pair_auc = auc(pairs_y[held_out], weak.predict_proba(pairs_x[held_out])[:, 1])

    # 2. With the judge's labels, each question held out in turn.
    supervised = {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "Linear SVM": make_pipeline(
            StandardScaler(), SVC(kernel="linear", class_weight="balanced")
        ),
        "Kernel SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", class_weight="balanced")
        ),
        "Neural network (one hidden layer of 16, Adam)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-2, learning_rate_init=0.01,
                          max_iter=5000, random_state=cfg.seed),
        ),
    }
    folds = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.seed).split(x, y, groups)
    )
    def scores_of(fitted: Any, rows: np.ndarray) -> np.ndarray:
        # An SVM gives a signed distance from its boundary, not a probability.
        if hasattr(fitted, "predict_proba"):
            return fitted.predict_proba(rows)[:, 1]
        return fitted.decision_function(rows)

    out_of_fold: dict[str, np.ndarray] = {}
    kept = np.zeros(len(y), dtype=bool)
    for name, estimator in supervised.items():
        scores = np.zeros(len(y))
        for train, test in folds:
            fitted = estimator.fit(x[train], y[train])
            scores[test] = scores_of(fitted, x[test])
            if name == "Logistic regression":
                # The cut-off comes from the training answers only.
                correct = scores_of(fitted, x[train])[y[train] == 1]
                kept[test] = scores[test] >= np.quantile(correct, 1 - KEEP_CORRECT)
        out_of_fold[name] = scores

    # One split of the questions is one draw; repeat with other splits for a spread.
    repeated: dict[str, list[float]] = {name: [] for name in supervised}
    for repeat in range(1, 6):
        other = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.seed + repeat)
        for name, estimator in supervised.items():
            scores = np.zeros(len(y))
            for train, test in other.split(x, y, groups):
                scores[test] = scores_of(estimator.fit(x[train], y[train]), x[test])
            repeated[name].append(float(roc_auc_score(y, scores)))

    # The check: logistic regression, blocking under the threshold.
    by_setup: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for answer, keep in zip(answers, kept, strict=True):
        tally = by_setup[answer["setup"]]
        tally["shown"] += 1
        tally["wrong"] += 1 - answer["correct"]
        tally["kept"] += int(keep)
        tally["kept_wrong"] += int(keep and not answer["correct"])
        tally["correct_blocked"] += int(not keep and answer["correct"])

    final = supervised["Logistic regression"].fit(x, y)
    threshold = round(float(np.quantile(scores_of(final, x)[y == 1], 1 - KEEP_CORRECT)), 4)
    out_dir = cfg.paths.models / "support_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(final, out_dir / "model.joblib")
    weights = dict(zip(ANSWER_FEATURES, final[-1].coef_[0].round(3).tolist(), strict=True))
    (out_dir / "model.json").write_text(
        json.dumps({"encoder": encoder_name, "features": ANSWER_FEATURES,
                    "threshold": threshold, "weights_on_standardized_features": weights},
                   indent=2),
        encoding="utf-8",
    )

    payload = {
        "judged_answers": len(answers),
        "judged_correct": int(y.sum()),
        "questions": len(set(groups)),
        "encoder": encoder_name,
        "training_pairs": {"supported": int(pairs_y.sum()),
                           "unsupported": int((1 - pairs_y).sum()),
                           "held_out_auc": pair_auc},
        "auc_without_labels": {name: auc(y, scores) for name, scores in label_free.items()},
        "auc_cross_validated": {name: auc(y, scores) for name, scores in out_of_fold.items()},
        "auc_repeated": {
            name: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v)), 3)}
            for name, v in repeated.items()
        },
        "keep_correct": KEEP_CORRECT,
        "threshold": threshold,
        "wrong_blocked": int((~kept & (y == 0)).sum()),
        "wrong_total": int((y == 0).sum()),
        "correct_blocked": int((~kept & (y == 1)).sum()),
        "correct_total": int((y == 1).sum()),
        "check_by_setup": {setup: dict(tally) for setup, tally in sorted(by_setup.items())},
        "weights_on_standardized_features": weights,
    }
    print(json.dumps(payload, indent=1))
    print(f"Run record: {save_run(cfg, 'eval support-check', payload)}")


if __name__ == "__main__":
    main()
