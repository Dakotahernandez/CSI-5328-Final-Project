"""Run Gemma training end to end on a tiny random model, to catch script errors.

Uses the real Gemma 4 model class and tokenizer but tiny random weights, so it
needs no GPU and says nothing about answer quality. Run this first on any new
machine: `python scripts/smoke_generator.py`. For another model, give its name:
`python scripts/smoke_generator.py Qwen/Qwen3-0.6B`.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from unnamed.config import load_config
from unnamed.rag.generate import generate_batch
from unnamed.train.generator import train_generator, turn_end


def tiny_model(model_name: str):
    config = copy.deepcopy(AutoConfig.from_pretrained(model_name))
    text = getattr(config, "text_config", config)
    text.hidden_size, text.intermediate_size = 32, 64
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 2, 1, 16
    text.num_hidden_layers = 4
    if hasattr(text, "num_kv_shared_layers"):
        # Gemma 4: one layer sharing keys and values, as in the real model.
        text.num_kv_shared_layers = 1
    if getattr(text, "layer_types", None):
        kinds = list(dict.fromkeys(text.layer_types))
        text.layer_types = (kinds * 4)[:4]
    return AutoModelForCausalLM.from_config(config, dtype=torch.float32)


def main() -> int:
    cfg = load_config()
    if len(sys.argv) > 1:
        cfg = cfg.model_copy(
            update={"generation": cfg.generation.model_copy(update={"model": sys.argv[1]})}
        )
    train_cfg = cfg.train.generator.model_copy(
        update={"quantize_4bit": False, "max_length": 128, "batch_size": 1,
                "gradient_accumulation": 1}
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.generation.model)
    model = tiny_model(cfg.generation.model)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        examples = root / "examples.jsonl"
        lines = [
            {"prompt": "Sources:\n[1234567_8] Hearsay is excluded.\n\nWhat is hearsay?",
             "completion": "Hearsay is excluded [1234567_8]."},
            {"prompt": "Sources:\n[1234567_9] Unrelated.\n\nWhat is hearsay?",
             "completion": train_cfg.refusal},
        ]
        examples.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
        before = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
        summary = train_generator(
            model, tokenizer, examples, root / "out", train_cfg, cfg.seed, max_steps=3
        )
        print("trained", summary)

        reloaded = PeftModel.from_pretrained(tiny_model(cfg.generation.model), root / "out")
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        assert trainable and all("lora_" in name for name in trainable)
        assert not any("vision" in name or "audio" in name for name in trainable)
        end = turn_end(tokenizer)
        print("end of turn:", repr(end))
        frozen_same = all(
            torch.equal(
                before[k.replace("base_model.model.", "").replace(".base_layer", "")], v.cpu()
            )
            for k, v in model.named_parameters()
            if "lora_" not in k
        )
        assert frozen_same, "base weights changed"
        reloaded.eval()
        ids = tokenizer("Hello", return_tensors="pt")
        output = reloaded.generate(**ids, max_new_tokens=3, do_sample=False)
        assert output.shape[1] > ids["input_ids"].shape[1]
        short = cfg.generation.model_copy(update={"max_new_tokens": 3})
        replies = generate_batch(reloaded, tokenizer, ["Hi", "A longer prompt here"], short)
        assert len(replies) == 2 and all(isinstance(reply, str) for reply in replies)
    print(
        f"OK: {len(trainable)} LoRA tensors trained, base frozen, adapter reloaded, "
        "generates one and several prompts"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
