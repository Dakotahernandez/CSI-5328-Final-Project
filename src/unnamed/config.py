"""Typed configuration for the pipeline.

All pipeline parameters live in ``config/default.yaml``. Experiment configs
are sparse overlays deep-merged on top of the defaults, so an ablation arm only
states the values it changes.

Nothing in this module hardcodes a pipeline constant -- if a value influences
results, it belongs in the YAML.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Project root is three parents up from this file: src/unnamed/config.py -> repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


class _Base(BaseModel):
    """Reject unknown keys so a typo in YAML fails loudly instead of silently."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


class Paths(_Base):
    data_raw: Path = Path("data/raw")
    data_processed: Path = Path("data/processed")
    database: Path = Path("data/unnamed.db")
    artifacts: Path = Path("artifacts")
    vectors: Path = Path("artifacts/vectors")
    manifest: Path = Path("artifacts/manifest.json")
    models: Path = Path("artifacts/models")
    runs: Path = Path("artifacts/runs")

    def resolve(self, root: Path) -> Paths:
        """Return a copy with every relative path anchored to ``root``."""
        resolved = {
            name: (root / value if not value.is_absolute() else value)
            for name, value in self
        }
        return Paths(**resolved)

    @property
    def directories(self) -> list[Path]:
        """Directories that ``unnamed init`` should create."""
        return [
            self.data_raw,
            self.data_processed,
            self.database.parent,
            self.artifacts,
            self.vectors,
            self.manifest.parent,
            self.models,
            self.runs,
        ]


class ChunkingConfig(_Base):
    # Folded into chunk_hash: bumping this invalidates the manifest on purpose.
    version: int = Field(1, ge=1)
    target_tokens: int = Field(512, gt=0)
    overlap_tokens: int = Field(80, ge=0)
    min_tokens: int = Field(64, gt=0)
    max_tokens: int = Field(640, gt=0)
    prefer_paragraph_boundaries: bool = True

    @model_validator(mode="after")
    def _check(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("chunking.overlap_tokens must be < target_tokens")
        if self.min_tokens > self.target_tokens:
            raise ValueError("chunking.min_tokens must be <= target_tokens")
        if self.max_tokens < self.target_tokens:
            raise ValueError("chunking.max_tokens must be >= target_tokens")
        return self


class EmbeddingConfig(_Base):
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dim: int = Field(384, gt=0)
    batch_size: int = Field(64, gt=0)
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    normalize: bool = True
    pooling: Literal["mean", "cls", "max"] = "mean"
    max_seq_length: int = Field(512, gt=0)


class HNSWConfig(_Base):
    m: int = Field(32, gt=0)
    ef_construction: int = Field(200, gt=0)
    ef_search: int = Field(128, gt=0)


class IVFConfig(_Base):
    nlist: int = Field(1024, gt=0)
    nprobe: int = Field(16, gt=0)
    auto_switch_threshold: int = Field(100000, gt=0)

    @model_validator(mode="after")
    def _check(self) -> IVFConfig:
        if self.nprobe > self.nlist:
            raise ValueError("index.ivf.nprobe must be <= nlist")
        return self


class IndexConfig(_Base):
    type: Literal["hnsw", "ivf"] = "hnsw"
    metric: Literal["inner_product", "l2"] = "inner_product"
    hnsw: HNSWConfig = Field(default_factory=HNSWConfig)
    ivf: IVFConfig = Field(default_factory=IVFConfig)


class DataConfig(_Base):
    # Which LePaRD file to load, as named in the dataset.
    lepard_rows: str = "top_10000_data.csv.gz"


class RetrievalConfig(_Base):
    mode: Literal["dense", "bm25"] = "dense"
    top_k: int = Field(10, gt=0)
    stopwords: list[str] = Field(default_factory=list)
    # None: the trained retriever if it exists, otherwise embedding.model.
    dense_model: str | None = None


class GenerationConfig(_Base):
    # none: this machine has no model. server: an OpenAI-style server, local or
    # remote. transformers: run the model and adapter in this process.
    backend: Literal["none", "server", "transformers"] = "none"
    server_url: str = "http://127.0.0.1:8081"
    timeout_seconds: float = Field(600.0, gt=0)
    adapter: str | None = None
    model: str = "google/gemma-4-E4B-it"
    max_new_tokens: int = Field(768, gt=0)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    # bitsandbytes is CUDA-only; `doctor` rejects this on non-CUDA devices.
    quantize_4bit: bool = False
    disclaimer: str


class CitationMarkerConfig(_Base):
    """Stage 1: deterministic check that every emitted marker is in context."""

    enabled: bool = True
    pattern: str = r"(?<!\w)\[(\d+(?:_\d+)?)\](?!\w)"

    @model_validator(mode="after")
    def _pattern_compiles(self) -> CitationMarkerConfig:
        try:
            compiled = re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"verify.citation_markers.pattern is not valid regex: {exc}") from exc
        if compiled.groups != 1:
            raise ValueError(
                "verify.citation_markers.pattern must have exactly one capture group "
                f"(the passage id); found {compiled.groups}"
            )
        return self


class VerifyConfig(_Base):
    citation_markers: CitationMarkerConfig = Field(default_factory=CitationMarkerConfig)


class RetrieverTrainConfig(_Base):
    min_query_chars: int = Field(20, ge=0)
    dev_fraction: float = Field(0.05, gt=0.0, lt=0.5)
    test_fraction: float = Field(0.05, gt=0.0, lt=0.5)
    max_train_pairs: int = Field(500000, gt=0)
    max_dev_pairs: int = Field(5000, gt=0)
    max_test_pairs: int = Field(5000, gt=0)
    epochs: float = Field(1.0, gt=0)
    batch_size: int = Field(64, gt=1)
    learning_rate: float = Field(2e-5, gt=0)
    warmup_ratio: float = Field(0.1, ge=0.0, lt=1.0)
    output: Path = Path("artifacts/models/retriever")
    # None: start from embedding.model.
    base_model: str | None = None
    # None: the base model's own limit.
    max_seq_length: int | None = Field(None, gt=0)
    # Train against a close-but-wrong passage per query, mined by `train mine-negatives`.
    hard_negatives: bool = False
    # The retriever that mines them, and which of its ranks to draw from. Skipping the
    # top ranks avoids passages that really answer the query but weren't the one cited.
    negatives_from: Path = Path("artifacts/models/retriever")
    negative_ranks: tuple[int, int] = (5, 30)

    @model_validator(mode="after")
    def _ranks_ordered(self) -> RetrieverTrainConfig:
        low, high = self.negative_ranks
        if not 1 <= low < high:
            raise ValueError(
                "train.retriever.negative_ranks must be [low, high] with 1 <= low < high"
            )
        return self


class GeneratorTrainConfig(_Base):
    quantize_4bit: bool = True
    oracle_fraction: float = Field(0.8, gt=0.0, lt=1.0)
    # Answers explaining less than this, outside their citations, are dropped.
    min_answer_words: int = Field(25, ge=0)
    # question: a plain question written for each example (train write-questions).
    # opinion: the opinion text before the answer, as CLERC gives it.
    context: Literal["question", "opinion"] = "question"
    sources: int = Field(5, gt=0)
    source_chars: int = Field(800, gt=0)
    context_chars: int = Field(1500, gt=0)
    max_examples: int | None = None
    refusal: str = "The sources do not support an answer."
    max_length: int = Field(2560, gt=0)
    lora_r: int = Field(16, gt=0)
    lora_alpha: int = Field(32, gt=0)
    lora_dropout: float = Field(0.05, ge=0.0, lt=1.0)
    epochs: float = Field(1.0, gt=0)
    batch_size: int = Field(1, gt=0)
    gradient_accumulation: int = Field(8, gt=0)
    learning_rate: float = Field(2e-4, gt=0)
    warmup_ratio: float = Field(0.05, ge=0.0, lt=1.0)
    save_steps: int = Field(500, gt=0)
    output: Path = Path("artifacts/models/generator")


class TrainConfig(_Base):
    retriever: RetrieverTrainConfig = Field(default_factory=RetrieverTrainConfig)
    generator: GeneratorTrainConfig = Field(default_factory=GeneratorTrainConfig)


class EvalConfig(_Base):
    questions_path: Path = Path("data/eval/questions.jsonl")
    # Dev fraction for `eval split-gold`; the split is stratified over
    # answerability and derived from the global seed.
    split_seed_fraction: float = Field(0.4, gt=0.0, lt=1.0)
    recall_at_k: list[int] = Field(default_factory=lambda: [1, 5, 10])
    generation_sample: int = Field(50, gt=0)


class LoggingConfig(_Base):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["rich", "plain", "json"] = "rich"
    file: Path | None = Path("artifacts/unnamed.log")


# --------------------------------------------------------------------------- #
# Root
# --------------------------------------------------------------------------- #


class Config(_Base):
    seed: int = 42
    paths: Paths = Field(default_factory=Paths)
    data: DataConfig = Field(default_factory=DataConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    # Populated by load_config(); not read from YAML.
    project_root: Path = Field(default=PROJECT_ROOT, exclude=True)
    source_files: list[Path] = Field(default_factory=list, exclude=True)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into ``base``, returning a new dict.

    Dicts merge key-by-key; every other type (including lists) is replaced
    wholesale, so an experiment overlay can override a list without having to
    restate its elements positionally.
    """
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping at the top level: {path}")
    return data


def load_config(
    path: Path | str | None = None,
    overlay: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Load and validate configuration.

    Args:
        path: Base config file. Defaults to ``config/default.yaml``.
        overlay: Optional sparse experiment config merged on top of the base.
        overrides: Optional in-memory dict merged last, for CLI flags.

    Returns:
        A validated :class:`Config` with every path anchored to the project root.
    """
    base_path = Path(path) if path else DEFAULT_CONFIG_PATH
    sources = [base_path]
    data = _read_yaml(base_path)

    if overlay:
        overlay_path = Path(overlay)
        data = deep_merge(data, _read_yaml(overlay_path))
        sources.append(overlay_path)

    if overrides:
        data = deep_merge(data, overrides)

    config = Config(**data)
    root = base_path.resolve().parent.parent
    return config.model_copy(
        update={
            "paths": config.paths.resolve(root),
            "project_root": root,
            "source_files": [p.resolve() for p in sources],
        }
    )
