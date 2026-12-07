"""Where answers get written. The rest of the pipeline only calls ``generate``.

``server`` talks to anything with an OpenAI-style chat API: llama-server with a
compressed Gemma on a laptop, or a remote machine. ``transformers`` runs the
model and any trained adapter in this process, on the CUDA machine.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Protocol

from unnamed.config import Config, GenerationConfig


class GeneratorError(RuntimeError):
    """The model could not be reached or gave nothing back."""


class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...


class ServerGenerator:
    def __init__(self, cfg: GenerationConfig) -> None:
        self._cfg = cfg

    def generate(self, prompt: str) -> str:
        body = {
            "model": self._cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self._cfg.max_new_tokens,
            "temperature": self._cfg.temperature,
            "top_p": self._cfg.top_p,
            # Gemma 4 can spend its whole budget thinking; training doesn't use this mode.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            f"{self._cfg.server_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            # A proxied server (RunPod, behind Cloudflare) refuses the default
            # Python-urllib User-Agent with 403.
            headers={"Content-Type": "application/json", "User-Agent": "unnamed-eval/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._cfg.timeout_seconds) as response:
                payload = json.load(response)
            text = payload["choices"][0]["message"]["content"]
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise GeneratorError(
                f"The model server at {self._cfg.server_url} failed: {exc}"
            ) from exc
        if not isinstance(text, str) or not text.strip():
            raise GeneratorError("The model server returned an empty answer.")
        return text.strip()


class TransformersGenerator:
    def __init__(self, cfg: GenerationConfig, adapter: str | None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._cfg = cfg
        self._tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto"}
        if cfg.quantize_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        model = AutoModelForCausalLM.from_pretrained(cfg.model, **kwargs)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            if cfg.merge_adapter and not cfg.quantize_4bit:
                # W + BA once, instead of the LoRA matmuls on every generated token.
                model = model.merge_and_unload()
        self._model = model.eval()

    def generate(self, prompt: str) -> str:
        return self.generate_many([prompt])[0]

    def generate_many(self, prompts: list[str], batch_size: int = 16) -> list[str]:
        replies: list[str] = []
        for start in range(0, len(prompts), batch_size):
            replies += generate_batch(
                self._model, self._tokenizer, prompts[start : start + batch_size], self._cfg
            )
        return replies


def chat_text(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    """A chat as the model sees it, with any thinking mode off (Gemma 4, Qwen 3).

    Training and answering both render prompts here, so they can't drift apart. A
    template that doesn't know about thinking ignores the setting.
    """
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )


def generate_batch(
    model: Any, tokenizer: Any, prompts: list[str], cfg: GenerationConfig
) -> list[str]:
    """Answer several prompts at once. Padding goes on the left, so every prompt ends
    right where its answer begins."""
    import torch

    texts = [
        chat_text(tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True)
        for prompt in prompts
    ]
    tokenizer.padding_side = "left"
    inputs = tokenizer(texts, add_special_tokens=False, return_tensors="pt", padding=True)
    inputs = inputs.to(model.device)
    sampling = cfg.temperature > 0
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=sampling,
            **({"temperature": cfg.temperature, "top_p": cfg.top_p} if sampling else {}),
        )
    new_tokens = output[:, inputs["input_ids"].shape[1] :]
    return [
        tokenizer.decode(tokens, skip_special_tokens=True).strip() for tokens in new_tokens
    ]


def build_generator(cfg: Config) -> Generator | None:
    """The configured model, or None if this machine has none set up."""
    generation = cfg.generation
    if generation.backend == "server":
        return ServerGenerator(generation)
    if generation.backend == "transformers":
        return TransformersGenerator(generation, generation.adapter)
    return None
