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
            headers={"Content-Type": "application/json"},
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
        self._model = model.eval()

    def generate(self, prompt: str) -> str:
        import torch

        text = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(text, add_special_tokens=False, return_tensors="pt")
        inputs = inputs.to(self._model.device)
        sampling = self._cfg.temperature > 0
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self._cfg.max_new_tokens,
                do_sample=sampling,
                **({"temperature": self._cfg.temperature, "top_p": self._cfg.top_p}
                   if sampling else {}),
            )
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def build_generator(cfg: Config) -> Generator | None:
    """The configured model, or None if this machine has none set up."""
    generation = cfg.generation
    if generation.backend == "server":
        return ServerGenerator(generation)
    if generation.backend == "transformers":
        return TransformersGenerator(generation, generation.adapter)
    return None
