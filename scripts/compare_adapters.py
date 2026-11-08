"""Answer the same questions with base Gemma and each trained adapter, one model load.

Usage: python scripts/compare_adapters.py QUESTIONS.jsonl NAME=ADAPTER_DIR [...]
Runs the full pipeline (search, answer, checks) with the configured retriever.
"""

from __future__ import annotations

import collections
import json
import sys
import time

from unnamed import db
from unnamed.config import load_config
from unnamed.rag.generate import TransformersGenerator
from unnamed.rag.pipeline import answer_question
from unnamed.rag.results import build_results
from unnamed.rag.retriever import build_retriever
from unnamed.verify.checks import prose_word_count


def main() -> int:
    questions_path, *named = sys.argv[1:]
    adapters = dict(item.split("=", 1) for item in named)
    cfg = load_config(overlay="config/experiments/a40.yaml")
    gen_cfg = cfg.generation.model_copy(update={"backend": "transformers", "quantize_4bit": False})
    first, *rest = adapters.items()
    generator = TransformersGenerator(gen_cfg, first[1])
    model = generator._model
    model.load_adapter(first[1], adapter_name=first[0])
    for name, path in rest:
        model.load_adapter(path, adapter_name=name)
    with open(questions_path) as handle:
        questions = [json.loads(line) for line in handle]
    refusal, pattern = cfg.train.generator.refusal, cfg.verify.citation_markers.pattern
    tally: collections.Counter[tuple[str, str, str]] = collections.Counter()

    with db.session(cfg.paths.database, read_only=True) as conn:
        retriever = build_retriever(cfg, conn)

        def retrieve(question: str):
            return build_results(conn, retriever.search(question, cfg.retrieval.top_k))

        for name in ["base", *adapters]:
            for question in questions:
                start = time.time()
                if name == "base":
                    with model.disable_adapter():
                        result = answer_question(
                            question["question"], generator, retrieve,
                            refusal=refusal, marker_pattern=pattern,
                        )
                else:
                    model.set_adapter(name)
                    result = answer_question(
                        question["question"], generator, retrieve,
                        refusal=refusal, marker_pattern=pattern,
                    )
                kind = "answerable" if question.get("relevant_case_ids") else "unanswerable"
                tally[name, kind, result.status] += 1
                words = prose_word_count(result.raw_answer or "")
                print(f"### [{name}] {question['question'][:70]} -> {result.status} "
                      f"({time.time() - start:.0f}s, {words} words outside citations)")
                print("   ", (result.raw_answer or "")[:300].replace("\n", " "))
                if result.problems:
                    print("    problems:", [(p.kind, p.text[:60]) for p in result.problems][:4])
                sys.stdout.flush()
    for key in sorted(tally):
        print(key, tally[key])
    return 0


if __name__ == "__main__":
    sys.exit(main())
