"""Preference tuning (DPO) on the student's own mistakes, round 2 variant C.

Supervised training shows the student only good answers. DPO also shows it bad ones
and lowers their likelihood relative to the good one (Rafailov et al. 2023; for RAG,
Trust-Align, report Appendix A). Here the pairs need no human:

- the student answers its own training prompts, sampling, as it would on new ones;
- a reply is *rejected* when a program can show it is wrong for that prompt: it fails
  the v4 filters (source checks, a distractor cited, a sentence its passages don't
  support, a hedge), a checker such as MiniCheck finds a claim unsupported, or it
  answers where the teacher refused (or refuses where the teacher answered);
- the teacher's target for the same prompt is *preferred*.

The loss is DPO's, against the adapter the student started from, plus the ordinary
training loss on the preferred answer, which keeps DPO from lowering the preferred
answer's likelihood along with the rejected one's.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from unnamed.config import GeneratorTrainConfig
from unnamed.rag.results import SearchResult
from unnamed.train.distill import judge_reply
from unnamed.train.generator import PadCollator, encode_example, turn_end

# question, reply, sources -> is it supported?
Verifier = Callable[[str, list[SearchResult]], bool]


def _as_prompt(example: dict[str, Any]) -> dict[str, Any]:
    """What ``judge_reply`` reads: the sources, and the ids an answer may cite."""
    return {"sources": example["sources"], "oracle_ids": example["allowed_ids"], "hard_ids": []}


def rejection_reason(
    reply: str,
    example: dict[str, Any],
    cfg: GeneratorTrainConfig,
    marker_pattern: str,
    verify: Verifier | None = None,
) -> str | None:
    """Why ``reply`` is worse than the teacher's target for this prompt, or None if it
    isn't shown to be."""
    reply = reply.strip()
    verdict = judge_reply(reply, _as_prompt(example), cfg, marker_pattern)
    if not example["answerable"]:
        return None if verdict == "refusal" else "answered where the teacher refused"
    if verdict == "refusal":
        return "refused where the teacher answered"
    if verdict != "answer":
        return verdict
    if verify is not None:
        sources = [SearchResult.model_validate(source) for source in example["sources"]]
        if not verify(reply, sources):
            return "a claim the checker finds unsupported"
    return None


def build_pairs(
    examples: list[dict[str, Any]],
    replies: list[list[str]],
    cfg: GeneratorTrainConfig,
    marker_pattern: str,
    verify: Verifier | None = None,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """One pair per prompt at most: the teacher's target against the first of the
    student's replies shown to be worse. Returns the pairs and why replies were
    rejected (or ``"fine"``)."""
    pairs: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    for example, candidates in zip(examples, replies, strict=True):
        for reply in candidates:
            reason = rejection_reason(reply, example, cfg, marker_pattern, verify)
            reasons[reason or "fine"] += 1
            if reason and reply.strip() != example["completion"].strip():
                pairs.append(
                    {"prompt": example["prompt"], "chosen": example["completion"],
                     "rejected": reply.strip(), "reason": reason}
                )
                break
    return pairs, reasons


def _encode_pair(
    tokenizer: Any, pair: dict[str, Any], max_length: int, end: str
) -> dict[str, dict[str, list[int]]] | None:
    chosen = encode_example(
        tokenizer, {"prompt": pair["prompt"], "completion": pair["chosen"]}, max_length, end
    )
    rejected = encode_example(
        tokenizer, {"prompt": pair["prompt"], "completion": pair["rejected"]}, max_length, end
    )
    if chosen is None or rejected is None:
        return None
    return {"chosen": chosen, "rejected": rejected}


def _sequence_logps(model: Any, batch: dict[str, Any]) -> tuple[Any, Any]:
    """Sum of the answer tokens' log-probabilities, and how many there are, per row."""
    import torch

    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logits = logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    picked = torch.gather(logits, 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    logps = (picked - torch.logsumexp(logits, dim=-1)) * mask
    return logps.sum(-1), mask.sum(-1)


def dpo_loss(
    policy_chosen: Any, policy_rejected: Any, ref_chosen: Any, ref_rejected: Any, beta: float
) -> tuple[Any, Any]:
    """DPO's loss, and the implied reward margin (positive when the pair is ranked right)."""
    import torch.nn.functional as F

    margin = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean(), (beta * margin).detach()


def train_dpo(
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, Any]],
    out_dir: Path,
    cfg: GeneratorTrainConfig,
    seed: int,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """One epoch of DPO on ``model``, a PEFT model whose adapter is trainable. The same
    adapter, before training, is the reference: its log-probabilities are computed once,
    up front."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    end = turn_end(tokenizer)
    encoded = [e for e in (_encode_pair(tokenizer, p, cfg.max_length, end) for p in pairs) if e]
    if not encoded:
        raise ValueError("No preference pair fits in max_length tokens")
    random.Random(seed).shuffle(encoded)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = PadCollator(pad_id)
    if torch.cuda.is_available():
        model.to("cuda")
    device = next(model.parameters()).device

    def batch_of(example: dict[str, Any]) -> dict[str, Any]:
        batch = collate([example["chosen"], example["rejected"]])
        return {key: value.to(device) for key, value in batch.items()}

    model.eval()
    reference: list[tuple[float, float]] = []
    with torch.no_grad():
        for example in encoded:
            logps, _ = _sequence_logps(model, batch_of(example))
            reference.append((logps[0].item(), logps[1].item()))

    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.dpo_learning_rate)
    steps = math.ceil(len(encoded) / cfg.gradient_accumulation)
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, int(0.1 * steps)), steps)
    totals: list[float] = []
    right: list[float] = []
    for index, example in enumerate(encoded):
        logps, lengths = _sequence_logps(model, batch_of(example))
        ref = torch.tensor(reference[index], device=device)
        loss, reward = dpo_loss(logps[:1], logps[1:], ref[:1], ref[1:], cfg.dpo_beta)
        loss = loss + cfg.dpo_sft_weight * (-logps[0] / lengths[0].clamp(min=1))
        (loss / cfg.gradient_accumulation).backward()
        totals.append(loss.item())
        right.append(float(reward.item() > 0))
        if (index + 1) % cfg.gradient_accumulation == 0 or index + 1 == len(encoded):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
        if (index + 1) % 80 == 0:
            recent = slice(-80, None)
            log(
                f"pair {index + 1}/{len(encoded)}: loss {sum(totals[recent]) / 80:.3f}, "
                f"ranked right {sum(right[recent]) / 80:.0%}"
            )
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    tail = max(1, len(totals) // 5)
    return {
        "pairs": len(encoded),
        "skipped_too_long": len(pairs) - len(encoded),
        "loss_last_fifth": sum(totals[-tail:]) / tail,
        "ranked_right_last_fifth": sum(right[-tail:]) / tail,
        "model": str(out_dir),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]
