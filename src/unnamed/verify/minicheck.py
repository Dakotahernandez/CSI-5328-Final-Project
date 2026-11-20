"""MiniCheck: a small trained model that says whether a document supports a claim.

The lexical support score counts shared words, so it can't tell a passage restated
faithfully from one reversed ("is immune" against "can be sued"). MiniCheck-Flan-T5-Large
(Tang, Laban and Durrett, EMNLP 2024; 770M parameters) reads the passage and the claim
together and matches GPT-4 at this on the LLM-AggreFact benchmark (report Appendix A).

The input and the scoring follow the authors' code (github.com/Liyan06/MiniCheck,
``minicheck/inference.py``): the encoder reads ``"predict: " + document + "</s>" +
claim``, the decoder takes one step from token 0, and the support probability is the
softmax over the logits of token 3 (unsupported) and token 209 (supported). A document
longer than 500 words is split into chunks of whole sentences, and a claim counts as
supported by its best chunk.

An answer scores the lowest support of its claim sentences, each checked against the
passages it cites (``support.claims``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from unnamed.verify.support import claims, split_sentences

MODEL = "lytang/MiniCheck-Flan-T5-Large"
_UNSUPPORTED, _SUPPORTED = 3, 209
CHUNK_WORDS = 500
THRESHOLD = 0.5


def chunk(document: str, words: int = CHUNK_WORDS) -> list[str]:
    """Whole sentences, at most ``words`` words a chunk (a longer sentence stands alone)."""
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in split_sentences(document) or [document]:
        size = len(sentence.split())
        if current and count + size > words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += size
    if current:
        chunks.append(" ".join(current))
    return chunks


class MiniCheck:
    def __init__(self, model_name: str = MODEL, device: str | None = None, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if device is None:
            device = (
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available() else "cpu"
            )
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device).eval()
        self._device = device
        self._batch_size = batch_size

    def support(self, pairs: list[tuple[str, str]]) -> list[float]:
        """For each (document, claim), the probability that the document supports it."""
        import torch

        flat: list[tuple[int, str, str]] = [
            (index, piece, claim)
            for index, (document, claim) in enumerate(pairs)
            for piece in chunk(document)
        ]
        best = [0.0] * len(pairs)
        eos = self._tokenizer.eos_token
        for start in range(0, len(flat), self._batch_size):
            batch = flat[start : start + self._batch_size]
            inputs = self._tokenizer(
                [f"predict: {piece}{eos}{claim}" for _, piece, claim in batch],
                max_length=2048, truncation=True, padding=True, return_tensors="pt",
            ).to(self._device)
            decoder = torch.zeros((len(batch), 1), dtype=torch.long, device=self._device)
            with torch.inference_mode():
                logits = self._model(**inputs, decoder_input_ids=decoder).logits[:, 0, :]
            probs = torch.softmax(logits[:, [_UNSUPPORTED, _SUPPORTED]].float(), dim=-1)[:, 1]
            for (index, _, _), prob in zip(batch, probs.tolist(), strict=True):
                best[index] = max(best[index], prob)
        return best

    def answer_scores(
        self, answers: list[tuple[str, dict[str, str]]], marker_pattern: str
    ) -> list[float | None]:
        """Each answer's weakest claim: (answer, passages by id) in, support out. None for
        an answer with no claim that cites a passage."""
        pairs: list[tuple[str, str]] = []
        owners: list[int] = []
        for index, (answer, passages) in enumerate(answers):
            for sentence, cited in claims(answer, passages, marker_pattern):
                if cited:
                    pairs.append(("\n\n".join(passages[c] for c in cited), sentence))
                    owners.append(index)
        scores: list[float | None] = [None] * len(answers)
        for owner, score in zip(owners, self.support(pairs), strict=True):
            current = scores[owner]
            scores[owner] = score if current is None else min(current, score)
        return scores


def build_minicheck(
    marker_pattern: str, threshold: float = THRESHOLD, model_name: str = MODEL
) -> Callable[[str, str, list[Any]], bool]:
    """MiniCheck as a yes-or-no on an answer, in the shape the pipeline's ``supported``
    takes. An answer with no claim to score has nothing to object to."""
    checker = MiniCheck(model_name)

    def supported(question: str, answer: str, sources: list[Any]) -> bool:
        passages = {source.passage_id: source.text for source in sources}
        score = checker.answer_scores([(answer, passages)], marker_pattern)[0]
        return score is None or score > threshold

    return supported
