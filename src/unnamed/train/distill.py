"""Build Gemma's training set from base Gemma's own answers, kept only when grounded.

Training on court paragraphs (v1 to v3) taught Gemma to sound like an opinion: a claim
written from what the judge knew about a case, with a source id attached. The excerpt a
training example shows holds only about a third of what its target says, so the model
learned to cite a passage for things the passage doesn't state.

Here the target is what base Gemma itself answers from the same prompt, and it is kept
only if a program can vouch for it:

- it passes the source checks its answers will face;
- it cites only the passages that belong to the question, never a distractor;
- every sentence that makes a claim shares enough of its wording with the passages it
  cites (``min_support``);
- it explains something (``min_answer_words``), and doesn't hedge.

When base Gemma refuses a prompt whose real excerpts don't answer the question, that is
kept as a refusal: the model should decline on-topic sources that fall short, not just
unrelated ones. As in RAFT, the rest of the refusals are prompts with only distractors.

With ``hard_distractors`` (round 2), some distractors are the passages most like the
question, from other cases. Such a passage may answer the question after all, so a
prompt that shows one with no real excerpt isn't given a refusal blindly: base Gemma
answers it too, and it becomes a refusal only if Gemma refuses, or an answer only if
Gemma's answer passes the filters.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from unnamed.config import GeneratorTrainConfig
from unnamed.rag.pipeline import _is_refusal
from unnamed.rag.prompts import build_prompt
from unnamed.rag.results import SearchResult
from unnamed.train.generator import build_sources, distractor_pool
from unnamed.verify.checks import check_answer, expand_marker_lists, prose_word_count
from unnamed.verify.support import answer_support, passages_by_id

# "The sources do not mention ...": neither an answer nor a clean refusal.
_HEDGE = re.compile(
    r"\b(?:sources?|passages?|excerpts?)\b[^.]{0,40}\b(?:do|does|did)\s+not\s+"
    r"(?:mention|state|address|discuss|explicitly|specif\w*|contain|provide|say|cover|explain)",
    re.IGNORECASE,
)


def build_prompts(
    rows: list[dict[str, Any]],
    cfg: GeneratorTrainConfig,
    seed: int,
    similar: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """One prompt per row, in a fixed order, so a stopped run picks up where it left off.

    Each row needs a ``question``. ``oracle_ids`` are the passages that belong to the
    question; an example with none shows only distractors. ``similar`` maps a question
    to the passages most like it (``train find-distractors``); ``hard_ids`` are the
    distractors taken from there.
    """
    rng = random.Random(seed)
    use_similar = bool(similar) and cfg.hard_distractors > 0
    prompts: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        answerable = rng.random() < cfg.oracle_fraction
        hard_ids: list[str] = []
        sources, marked = build_sources(
            row, distractor_pool(rows, index, rng), cfg, rng, answerable=answerable,
            similar=(similar or {}).get(row["question"]) if use_similar else None,
            hard_ids=hard_ids,
        )
        prompts.append(
            {
                "index": index,
                "prompt": build_prompt(row["question"], sources, cfg.refusal, cfg.prompt),
                "oracle_ids": sorted(marked.values()),
                "hard_ids": sorted(hard_ids),
                "sources": [source.model_dump() for source in sources],
            }
        )
    return prompts


def allowed_ids(example: dict[str, Any]) -> set[str]:
    """What an answer may cite: the real excerpts, or, on a prompt that has none but
    shows on-topic passages, any passage shown (nothing marks one as wrong)."""
    if example["oracle_ids"]:
        return set(example["oracle_ids"])
    return {source["passage_id"] for source in example["sources"]}


def judge_reply(
    reply: str, example: dict[str, Any], cfg: GeneratorTrainConfig, marker_pattern: str
) -> str:
    """``answer`` or ``refusal`` if the reply can be a training target, else why not."""
    if _is_refusal(reply, cfg.refusal, marker_pattern):
        return "refusal"
    # An answer that hit the length limit stops mid-sentence, and would teach that.
    if not reply.rstrip().endswith((".", "]", '"', "”", ")")):
        return "cut off"
    sources = [SearchResult.model_validate(source) for source in example["sources"]]
    if not check_answer(reply, sources, marker_pattern).passed:
        return "failed the source checks"
    cited = set(re.findall(marker_pattern, expand_marker_lists(reply)))
    if cited - allowed_ids(example):
        return "cited a distractor"
    if _HEDGE.search(reply):
        return "hedged"
    support = answer_support(reply, passages_by_id(sources), marker_pattern)
    if support.lowest is None or support.lowest < cfg.min_support:
        return "a sentence its sources don't support"
    if prose_word_count(reply) < cfg.min_answer_words:
        return "too short"
    return "answer"


def _digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def read_replies(cache_path: Path, prompts: dict[int, str] | None = None) -> dict[int, str]:
    """Saved replies by row. With ``prompts``, only replies to those exact prompts count:
    a different ``--limit`` builds different prompts, and an old reply would be wrong."""
    if not cache_path.exists():
        return {}
    replies: dict[int, str] = {}
    with cache_path.open(encoding="utf-8") as handle:
        for record in map(json.loads, handle):
            index = record["index"]
            if prompts is None or record.get("prompt") == _digest(prompts.get(index, "")):
                replies[index] = record["reply"]
    return replies


def distill(
    rows: list[dict[str, Any]],
    out_path: Path,
    cache_path: Path,
    generate_many: Callable[[list[str]], list[str]],
    cfg: GeneratorTrainConfig,
    marker_pattern: str,
    seed: int,
    *,
    batch_size: int = 64,
    on_progress: Callable[[int, int], None] = lambda _done, _total: None,
    similar: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Answer every prompt that has real or on-topic passages, filter, and write the
    training file.

    Replies are saved to ``cache_path`` as they come, so a stopped run loses nothing.
    """
    examples = build_prompts(rows, cfg, seed, similar)
    with_passages = [e for e in examples if e["oracle_ids"] or e["hard_ids"]]
    replies = read_replies(cache_path, {e["index"]: e["prompt"] for e in with_passages})
    todo = [example for example in with_passages if example["index"] not in replies]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cache:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            for example, reply in zip(
                batch, generate_many([e["prompt"] for e in batch]), strict=True
            ):
                replies[example["index"]] = reply
                record = {
                    "index": example["index"],
                    "prompt": _digest(example["prompt"]),
                    "reply": reply,
                }
                cache.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache.flush()
            on_progress(len(with_passages) - len(todo) + start + len(batch), len(with_passages))

    verdicts: Counter[str] = Counter()
    answers: list[dict[str, Any]] = []
    fell_short: list[dict[str, Any]] = []
    def row(example: dict[str, Any], completion: str, answerable: bool) -> dict[str, Any]:
        # The sources and what may be cited go along, so `train dpo` can check the
        # student's own replies to the same prompt.
        return {
            "prompt": example["prompt"], "completion": completion, "answerable": answerable,
            "sources": example["sources"], "allowed_ids": sorted(allowed_ids(example)),
        }

    for example in with_passages:
        reply = replies[example["index"]].strip()
        verdict = judge_reply(reply, example, cfg, marker_pattern)
        verdicts[verdict] += 1
        if verdict == "answer":
            answers.append(row(example, reply, True))
        elif verdict == "refusal":
            fell_short.append(row(example, cfg.refusal, False))
    only_distractors = [
        row(example, cfg.refusal, False)
        for example in examples
        if not example["oracle_ids"] and not example["hard_ids"]
    ]

    # Refusals are the same share of the set as before; half of them, where there are
    # enough, are real passages that fell short, the hard kind.
    rng = random.Random(seed)
    wanted = round(len(answers) * (1 - cfg.oracle_fraction) / cfg.oracle_fraction)
    rng.shuffle(fell_short)
    rng.shuffle(only_distractors)
    hard = fell_short[: wanted // 2]
    easy = only_distractors[: wanted - len(hard)]
    # With on-topic distractors (round 2) almost no prompt shows only unrelated
    # passages, so the refusals they would have given come from those that fell short.
    hard = fell_short[: wanted - len(easy)]
    chosen = answers + hard + easy
    rng.shuffle(chosen)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for example in chosen:
            out.write(json.dumps(example, ensure_ascii=False) + "\n")
    return {
        "prompts_with_passages": len(with_passages),
        "verdicts": dict(verdicts.most_common()),
        "answers": len(answers),
        "refusals_passages_fell_short": len(hard),
        "refusals_only_distractors": len(easy),
        "examples": len(chosen),
    }


def find_similar(
    rows: list[dict[str, Any]],
    encode: Callable[[list[str]], Any],
    top_k: int = 10,
) -> dict[str, list[str]]:
    """For each row's question, the excerpts most like it from other cases, best first.

    ``encode`` turns texts into unit-length vectors (one row each), so a dot product is
    cosine similarity. Excerpts of a case the row itself cites are never chosen: they
    would be the answer, not a distractor.
    """
    import numpy as np

    seen: dict[str, str] = {}
    for row in rows:
        for short in row["short_citations"]:
            text = short.split("\n\n", 1)[-1].strip()
            if text and text not in seen:
                seen[text] = short.split("\n\n", 1)[0]
    texts = list(seen)
    cites = [seen[text] for text in texts]
    passages = np.asarray(encode(texts), dtype=np.float32)
    questions = np.asarray(encode([row["question"] for row in rows]), dtype=np.float32)
    similar: dict[str, list[str]] = {}
    width = min(len(texts), top_k * 5)
    for start in range(0, len(rows), 256):
        scores = questions[start : start + 256] @ passages.T
        best = np.argpartition(-scores, width - 1, axis=1)[:, :width]
        for offset, candidates in enumerate(best):
            row = rows[start + offset]
            own = {cite for cite, _ in row["citations"]}
            ranked = sorted(candidates, key=lambda j, o=offset: -scores[o, j])
            similar[row["question"]] = [
                texts[j] for j in ranked if cites[j] not in own
            ][:top_k]
    return similar


def read_similar(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as handle:
        return {record["question"]: record["passages"] for record in map(json.loads, handle)}


def write_similar(path: Path, similar: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for question, passages in similar.items():
            record = {"question": question, "passages": passages}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
