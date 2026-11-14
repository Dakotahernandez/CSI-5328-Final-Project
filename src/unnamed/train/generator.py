"""Train Gemma 4 to answer from sources, and to refuse without them, following RAFT.

Each CLERC example is a stretch of an opinion, the paragraph that came next, and
excerpts of the cases that paragraph cites. Most examples show those excerpts
among distractors, with the real paragraph as the target. The rest show only
distractors, with a refusal as the target.

Judges cite far more than an excerpt shows, and copying that would teach Gemma to
cite things it wasn't given. So a target keeps only the sentences that pass the
same checks its answers will face, and an example with none left is dropped.
Cleaning can leave a target that is little more than citations, and training on
those taught Gemma to answer with citations alone, so short targets are dropped too.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unnamed.config import GeneratorTrainConfig
from unnamed.rag.prompts import build_prompt
from unnamed.rag.results import CaseSummary, SearchResult
from unnamed.verify.checks import check_answer, prose_word_count
from unnamed.verify.support import split_sentences

_TURN_END = "<turn|>\n"

def _excerpt(short_citation: str) -> str:
    """CLERC writes these as ``<citation>\\n\\n<excerpt>``."""
    return short_citation.split("\n\n", 1)[-1].strip()


def _source_id(rng: random.Random) -> str:
    """Same shape as real passage ids, and random so position teaches nothing."""
    return f"{rng.randrange(10**6, 10**8)}_{rng.randrange(100)}"


def _window(excerpt: str, gold_text: str, size: int) -> str:
    """Show ``size`` characters of an excerpt, around anything the target quotes from it."""
    if len(excerpt) <= size:
        return excerpt
    for quote in re.findall(r"“([^”]{20,})”", gold_text):
        at = excerpt.find(quote[:40])
        if at >= 0:
            start = max(0, min(at - size // 4, len(excerpt) - size))
            return excerpt[start : start + size]
    return excerpt[:size]


def _case_name_for(cite: str, gold_text: str) -> str | None:
    """Judges write ``Smith v. Jones, 514 F.2d 561``; CLERC gives only the reporter."""
    pattern = r"((?:[A-Z][\w'’&.-]*,?\s+){1,6}v\.\s+[A-Z][^,;]{0,60}),\s+" + re.escape(cite)
    match = re.search(pattern, gold_text)
    if not match:
        return None
    return re.sub(r"^(?:See|In|Under|But|Cf\.|Accord|And|As|Also)\s+", "", match[1])


def clean_target(text: str, sources: list[SearchResult], marker_pattern: str) -> str | None:
    """Keep the sentences the checks accept. None unless the result passes as a whole."""
    kept = []
    for sentence in split_sentences(text):
        # An unmatched quotation mark means the sentence was cut mid-quote.
        if sentence.count('"') % 2 or sentence.count("“") != sentence.count("”"):
            continue
        report = check_answer(sentence, sources, marker_pattern)
        if all(problem.kind == "no_citation" for problem in report.problems):
            kept.append(sentence)
    cleaned = " ".join(kept)
    return cleaned if check_answer(cleaned, sources, marker_pattern).passed else None


def add_markers(text: str, citations: dict[str, str]) -> str:
    """Put each source's ID after its citation, past any pin cite and parenthetical."""
    for cite, source_id in citations.items():
        pattern = re.escape(cite) + r"(?:,\s*\d+(?:\s*[-–]\s*\d+)?)*(?:\s*\([^()]*\))?"
        text = re.sub(pattern, lambda match, s=source_id: f"{match[0]} [{s}]", text, count=1)
    return text


def _context(row: dict[str, Any], cfg: GeneratorTrainConfig) -> str:
    if cfg.context == "question":
        return row["question"]
    return row["previous_text"][-cfg.context_chars :]


def build_sources(
    row: dict[str, Any],
    distractor_pool: list[str],
    cfg: GeneratorTrainConfig,
    rng: random.Random,
    *,
    answerable: bool,
) -> tuple[list[SearchResult], dict[str, str]]:
    """The sources one example shows, shuffled, and each real citation's source id.

    An answerable example shows excerpts of the cases its paragraph cites, filled up
    with distractors. An unanswerable one shows only distractors.
    """
    sources: list[SearchResult] = []
    marked: dict[str, str] = {}

    def add_source(cite: str | None, name: str | None, text: str) -> None:
        source_id = _source_id(rng)
        if cite:
            marked[cite] = source_id
        sources.append(
            SearchResult(
                rank=len(sources) + 1, score=1.0, passage_id=source_id, text=text,
                char_start=None, char_end=None,
                case=CaseSummary(
                    case_id=source_id, case_name=name, reporter_cite=cite,
                    court=None, decision_date=None,
                ),
            )
        )

    if answerable:
        pairs = zip(row["citations"], row["short_citations"], strict=True)
        for (cite, _), short in list(pairs)[: cfg.sources]:
            excerpt = _window(_excerpt(short), row["gold_text"], cfg.source_chars)
            add_source(cite, _case_name_for(cite, row["gold_text"]), excerpt)
    while len(sources) < cfg.sources and distractor_pool:
        add_source(None, None, rng.choice(distractor_pool)[: cfg.source_chars])
    rng.shuffle(sources)
    return sources, marked


def distractor_pool(rows: list[dict[str, Any]], index: int, rng: random.Random) -> list[str]:
    """Excerpts from other examples, so they can't contain this example's sources."""
    own = {cite for cite, _ in rows[index]["citations"]}
    return [
        _excerpt(short)
        for other_index in rng.sample(range(len(rows)), min(len(rows), 40))
        if other_index != index
        for short in rows[other_index]["short_citations"]
        if short.split("\n\n", 1)[0] not in own
    ]


def build_example(
    row: dict[str, Any],
    distractor_pool: list[str],
    cfg: GeneratorTrainConfig,
    marker_pattern: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    """One training example, or None if nothing in its target can be supported."""
    answerable = rng.random() < cfg.oracle_fraction
    sources, marked = build_sources(row, distractor_pool, cfg, rng, answerable=answerable)
    if answerable:
        completion = clean_target(
            add_markers(row["gold_text"], marked), sources, marker_pattern
        )
        if completion is None:
            return None
    else:
        completion = cfg.refusal

    return {
        "prompt": build_prompt(_context(row, cfg), sources, cfg.refusal),
        "completion": completion,
        "answerable": answerable,
    }


def prepare_examples(
    rows_path: Path,
    out_path: Path,
    cfg: GeneratorTrainConfig,
    marker_pattern: str,
    seed: int,
    questions: dict[int, str] | None = None,
) -> dict[str, int]:
    """``questions`` maps a row's position in ``rows_path`` to its written question.
    With ``context: question``, a row without one is skipped."""
    with rows_path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    no_question = 0
    if cfg.context == "question":
        questions = questions or {}
        no_question = sum(index not in questions for index in range(len(rows)))
        rows = [row | {"question": questions[i]} for i, row in enumerate(rows) if i in questions]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if cfg.max_examples is not None:
        rows = rows[: cfg.max_examples]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    answers: list[dict[str, Any]] = []
    refusals: list[dict[str, Any]] = []
    dropped = too_short = 0
    for index, row in enumerate(rows):
        example = build_example(
            row, distractor_pool(rows, index, rng), cfg, marker_pattern, rng
        )
        if example is None:
            dropped += 1
        elif example["answerable"] and (
            prose_word_count(example["completion"]) < cfg.min_answer_words
        ):
            too_short += 1
        else:
            (answers if example["answerable"] else refusals).append(example)

    # Cleaning drops only answers, so trim refusals back to the intended mix.
    wanted_refusals = round(len(answers) * (1 - cfg.oracle_fraction) / cfg.oracle_fraction)
    extra_refusals = max(0, len(refusals) - wanted_refusals)
    refusals = refusals[:wanted_refusals]
    examples = answers + refusals
    rng.shuffle(examples)
    with out_path.open("w", encoding="utf-8") as out:
        for example in examples:
            out.write(json.dumps(example, ensure_ascii=False) + "\n")
    return {
        "answerable": len(answers),
        "refusals": len(refusals),
        "dropped_unsupported": dropped,
        "dropped_too_short": too_short,
        "skipped_no_question": no_question,
        "dropped_extra_refusals": extra_refusals,
    }


def encode_example(
    tokenizer: Any, example: dict[str, Any], max_length: int
) -> dict[str, list[int]] | None:
    """Tokenize so loss covers only the answer. An example too long to fit is skipped,
    because cutting it could remove the instructions or the sources it relies on."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": example["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(example["completion"] + _TURN_END, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(answer_ids) > max_length:
        return None
    return {
        "input_ids": prompt_ids + answer_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(answer_ids)),
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


@dataclass
class PadCollator:
    pad_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        longest = max(len(feature["input_ids"]) for feature in features)

        def padded(key: str, value: int) -> torch.Tensor:
            return torch.tensor(
                [f[key] + [value] * (longest - len(f[key])) for f in features], dtype=torch.long
            )

        return {
            "input_ids": padded("input_ids", self.pad_id),
            "attention_mask": padded("attention_mask", 0),
            "labels": padded("labels", -100),
        }


def attach_lora(model: Any, cfg: GeneratorTrainConfig) -> Any:
    """Add LoRA to the text model only. Gemma 4's vision and audio parts stay untouched."""
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def load_base_model(model_name: str, cfg: GeneratorTrainConfig) -> Any:
    """16 GB of VRAM can't hold E4B at 16-bit, so a card that size loads it in 4-bit.
    A 48 GB card like the A40 trains it at 16-bit, set by config/experiments/a40.yaml."""
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not cfg.quantize_4bit:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=quantization, device_map={"": 0}
    )
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)


def train_generator(
    model: Any,
    tokenizer: Any,
    examples_path: Path,
    out_dir: Path,
    cfg: GeneratorTrainConfig,
    seed: int,
    max_steps: int = -1,
) -> dict[str, Any]:
    """Train the LoRA adapter on ``model`` and save only the adapter."""
    import torch
    from transformers import Trainer, TrainingArguments

    with examples_path.open(encoding="utf-8") as handle:
        all_encoded = [
            encode_example(tokenizer, json.loads(line), cfg.max_length) for line in handle
        ]
    encoded = [example for example in all_encoded if example is not None]
    if not encoded:
        raise ValueError(f"No example in {examples_path} fits in {cfg.max_length} tokens")
    model = attach_lora(model, cfg)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        max_steps=max_steps,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_ratio,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=seed,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        logging_steps=20,
        remove_unused_columns=False,
        report_to="none",
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    trainer = Trainer(
        model=model, args=args, train_dataset=encoded, data_collator=PadCollator(pad_id)
    )
    # A run stopped partway picks up from its latest checkpoint.
    resume = any((out_dir / "checkpoints").glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=resume or None)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return {
        "examples": len(encoded),
        "skipped_too_long": len(all_encoded) - len(encoded),
        "training_loss": result.training_loss,
        "model": str(out_dir),
    }
