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
"""

from __future__ import annotations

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
) -> list[dict[str, Any]]:
    """One prompt per row, in a fixed order, so a stopped run picks up where it left off.

    Each row needs a ``question``. ``oracle_ids`` are the passages that belong to the
    question; an example with none shows only distractors.
    """
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        answerable = rng.random() < cfg.oracle_fraction
        sources, marked = build_sources(
            row, distractor_pool(rows, index, rng), cfg, rng, answerable=answerable
        )
        prompts.append(
            {
                "index": index,
                "prompt": build_prompt(row["question"], sources, cfg.refusal),
                "oracle_ids": sorted(marked.values()),
                "sources": [source.model_dump() for source in sources],
            }
        )
    return prompts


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
    if cited - set(example["oracle_ids"]):
        return "cited a distractor"
    if _HEDGE.search(reply):
        return "hedged"
    support = answer_support(reply, passages_by_id(sources), marker_pattern)
    if support.lowest is None or support.lowest < cfg.min_support:
        return "a sentence its sources don't support"
    if prose_word_count(reply) < cfg.min_answer_words:
        return "too short"
    return "answer"


def read_replies(cache_path: Path) -> dict[int, str]:
    if not cache_path.exists():
        return {}
    with cache_path.open(encoding="utf-8") as handle:
        return {record["index"]: record["reply"] for record in map(json.loads, handle)}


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
) -> dict[str, Any]:
    """Answer every prompt that has real passages, filter, and write the training file.

    Replies are saved to ``cache_path`` as they come, so a stopped run loses nothing.
    """
    examples = build_prompts(rows, cfg, seed)
    with_passages = [example for example in examples if example["oracle_ids"]]
    replies = read_replies(cache_path)
    todo = [example for example in with_passages if example["index"] not in replies]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cache:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            for example, reply in zip(
                batch, generate_many([e["prompt"] for e in batch]), strict=True
            ):
                replies[example["index"]] = reply
                record = {"index": example["index"], "reply": reply}
                cache.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache.flush()
            on_progress(len(with_passages) - len(todo) + start + len(batch), len(with_passages))

    verdicts: Counter[str] = Counter()
    answers: list[dict[str, Any]] = []
    fell_short: list[dict[str, Any]] = []
    for example in with_passages:
        reply = replies[example["index"]].strip()
        verdict = judge_reply(reply, example, cfg, marker_pattern)
        verdicts[verdict] += 1
        if verdict == "answer":
            answers.append({"prompt": example["prompt"], "completion": reply, "answerable": True})
        elif verdict == "refusal":
            fell_short.append(
                {"prompt": example["prompt"], "completion": cfg.refusal, "answerable": False}
            )
    only_distractors = [
        {"prompt": example["prompt"], "completion": cfg.refusal, "answerable": False}
        for example in examples
        if not example["oracle_ids"]
    ]

    # Refusals are the same share of the set as before; half of them, where there are
    # enough, are real passages that fell short, the hard kind.
    rng = random.Random(seed)
    wanted = round(len(answers) * (1 - cfg.oracle_fraction) / cfg.oracle_fraction)
    rng.shuffle(fell_short)
    rng.shuffle(only_distractors)
    hard = fell_short[: wanted // 2]
    easy = only_distractors[: wanted - len(hard)]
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
