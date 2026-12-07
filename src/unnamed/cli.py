"""Unnamed command-line interface.

``init``, ``doctor``, ``config``, and ``eval split-gold`` are implemented. The
remaining commands are declared with their real signatures but exit with a
clear "not yet built" message, so ``--help`` documents the whole pipeline.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from unnamed import DISCLAIMER, __version__
from unnamed import db as db_module
from unnamed.config import DEFAULT_CONFIG_PATH, Config, load_config

console = Console()

app = typer.Typer(
    name="unnamed",
    help="Legal question answering that refuses to hallucinate. Not legal advice.",
    no_args_is_help=True,
    add_completion=False,
)
train_app = typer.Typer(name="train", help="Prepare data and train models.", no_args_is_help=True)
data_app = typer.Typer(name="data", help="Download and load datasets.", no_args_is_help=True)
eval_app = typer.Typer(name="eval", help="Evaluation harness.", no_args_is_help=True)
config_app = typer.Typer(name="config", help="Inspect and validate configuration.",
                         no_args_is_help=True)
app.add_typer(data_app)
app.add_typer(train_app)
app.add_typer(eval_app)
app.add_typer(config_app)


# --------------------------------------------------------------------------- #
# Shared state
# --------------------------------------------------------------------------- #


@dataclass
class State:
    config_path: Path = DEFAULT_CONFIG_PATH
    experiment: Path | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    _config: Config | None = None

    def reset(
        self,
        config_path: Path,
        experiment: Path | None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """Re-arm for a fresh invocation.

        ``state`` is module-level, so a cached Config would leak between
        invocations whenever the app is driven more than once in a single
        process -- the test runner does that.
        """
        self.config_path = config_path
        self.experiment = experiment
        self.overrides = overrides or {}
        self._config = None

    def config(self) -> Config:
        """Load config once per invocation, reporting validation errors cleanly."""
        if self._config is None:
            try:
                self._config = load_config(
                    self.config_path, self.experiment, self.overrides or None
                )
            except FileNotFoundError as exc:
                console.print(f"[red]Config not found:[/red] {exc}")
                raise typer.Exit(code=1) from exc
            except Exception as exc:
                console.print(Panel(str(exc), title="[red]Invalid configuration[/red]",
                                    border_style="red"))
                raise typer.Exit(code=1) from exc
        return self._config


state = State()


def _parse_overrides(items: list[str]) -> dict[str, Any]:
    """Turn ``retrieval.mode=bm25`` into ``{"retrieval": {"mode": "bm25"}}``."""
    overrides: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise typer.BadParameter(f"expected KEY=VALUE, got {item!r}", param_hint="--set")
        node = overrides
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw)
    return overrides


def _emit_json(payload: dict[str, Any]) -> None:
    console.print_json(json.dumps(payload, default=str))


# invoke_without_command=True so `--version` reaches this callback instead of
# Click rejecting the call with "Missing command."
@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Path = typer.Option(
        DEFAULT_CONFIG_PATH, "--config", "-c", help="Base config file.",
        show_default=str(DEFAULT_CONFIG_PATH.name),
    ),
    experiment: Path | None = typer.Option(
        None, "--experiment", "-e",
        help="Sparse experiment overlay merged on top of the base config.",
    ),
    set_: list[str] = typer.Option(
        [], "--set", help="Override one setting, e.g. retrieval.mode=bm25. Repeatable.",
    ),
    version: bool = typer.Option(False, "--version", help="Print version and exit."),
) -> None:
    """Global options applied to every subcommand."""
    if version:
        console.print(f"unnamed {__version__}")
        raise typer.Exit()
    state.reset(config, experiment, _parse_overrides(set_))
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


# --------------------------------------------------------------------------- #
# init
# --------------------------------------------------------------------------- #


@app.command("init")
def init_cmd(
    force: bool = typer.Option(False, "--force", help="Recreate directories even if present."),
) -> None:
    """Create the directory layout and the SQLite schema."""
    cfg = state.config()

    created: list[Path] = []
    for directory in cfg.paths.directories:
        if not directory.exists() or force:
            directory.mkdir(parents=True, exist_ok=True)
            created.append(directory)

    db_path, applied = db_module.init_db(cfg.paths.database)

    with db_module.session(db_path, read_only=True) as conn:
        version = db_module.get_schema_version(conn)
        counts = db_module.table_counts(conn)

    table = Table(title="unnamed init", show_header=True, header_style="bold")
    table.add_column("Item")
    table.add_column("Value", overflow="fold")
    table.add_row("Config", str(cfg.source_files[0]))
    if len(cfg.source_files) > 1:
        table.add_row("Experiment overlay", str(cfg.source_files[1]))
    table.add_row("Database", str(db_path))
    table.add_row("Schema version", str(version))
    table.add_row(
        "Migrations applied",
        ", ".join(str(v) for v in applied) if applied else "none (already current)",
    )
    table.add_row(
        "Directories created",
        "\n".join(str(p.relative_to(cfg.project_root)) for p in created) if created else "none",
    )
    console.print(table)

    populated = {name: n for name, n in counts.items() if n > 0}
    if populated:
        console.print(f"Existing rows: {populated}")
    console.print("[green]Ready.[/green] Next: [bold]unnamed doctor[/bold]")


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #

# (import name, pip package) per extras group -- doctor reports per group so a
# CPU-only machine can see exactly what it is missing.
_DEPENDENCY_GROUPS: dict[str, list[tuple[str, str]]] = {
    "core": [
        ("typer", "typer"),
        ("rich", "rich"),
        ("pydantic", "pydantic"),
        ("yaml", "pyyaml"),
    ],
    "embed": [
        ("torch", "torch"),
        ("sentence_transformers", "sentence-transformers"),
        ("transformers", "transformers"),
        ("numpy", "numpy"),
        ("accelerate", "accelerate"),
    ],
    "rag": [
        ("rank_bm25", "rank-bm25"),
    ],
    "api": [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
    ],
}


def _module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _detect_device() -> tuple[str, str]:
    """Return ``(device, detail)`` for the best available compute backend."""
    if not _module_available("torch"):
        return "unknown", "torch not installed -- CPU fallback path applies"
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", "Apple Silicon GPU"
    return "cpu", f"{platform.processor() or platform.machine()} -- CPU fallback path"


@app.command("doctor")
def doctor_cmd(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable output."),
) -> None:
    """Check environment, dependencies, config, and database state."""
    report: dict[str, Any] = {"ok": True, "problems": [], "warnings": []}

    # -- Python ---------------------------------------------------------------
    py = sys.version_info
    py_ok = (py.major, py.minor) >= (3, 10)
    report["python"] = {
        "version": platform.python_version(),
        "executable": sys.executable,
        "ok": py_ok,
    }
    if not py_ok:
        report["ok"] = False
        report["problems"].append(f"Python {platform.python_version()} is below the 3.10 minimum.")

    # -- Config ---------------------------------------------------------------
    try:
        cfg: Config | None = state.config()
        report["config"] = {
            "ok": True,
            "sources": [str(p) for p in cfg.source_files],
            "seed": cfg.seed,
            "embedding_model": cfg.embedding.model,
        }
    except typer.Exit:
        cfg = None
        report["ok"] = False
        report["config"] = {"ok": False}
        report["problems"].append("Config failed to load or validate.")

    # -- Dependencies ---------------------------------------------------------
    deps: dict[str, dict[str, bool]] = {}
    for group, modules in _DEPENDENCY_GROUPS.items():
        deps[group] = {pip: _module_available(mod) for mod, pip in modules}
        missing = [pip for pip, present in deps[group].items() if not present]
        if missing and group == "core":
            report["ok"] = False
            report["problems"].append(f"Missing core dependencies: {', '.join(missing)}")
        elif missing:
            report["warnings"].append(
                f"Group '{group}' incomplete: {', '.join(missing)} "
                f"(install with `pip install -e '.[{group}]'`)"
            )
    report["dependencies"] = deps

    # -- Compute --------------------------------------------------------------
    device, detail = _detect_device()
    report["device"] = {"detected": device, "detail": detail}
    if device == "cpu":
        report["warnings"].append(
            "No GPU detected. Inference still runs on CPU, but train on the CUDA machine."
        )

    # -- Quantization / device compatibility ----------------------------------
    # bitsandbytes 4-bit is CUDA-only. Silently ignoring this produces a load
    # error deep in generation; catching it here costs nothing.
    if cfg and cfg.generation.quantize_4bit and device != "cuda":
        detail = (
            "4-bit via bitsandbytes requires CUDA. On Apple Silicon use MLX or "
            "llama.cpp/GGUF instead."
        )
        if device == "unknown":
            # torch is absent, so the device is unverifiable rather than wrong.
            report["warnings"].append(
                f"generation.quantize_4bit is true but torch is not installed, so the "
                f"device cannot be checked. {detail}"
            )
        else:
            report["ok"] = False
            report["problems"].append(
                f"generation.quantize_4bit is true but the detected device is "
                f"'{device}'. {detail}"
            )

    # -- Verification stack ---------------------------------------------------
    if cfg:
        report["verify"] = {
            "citation_markers": cfg.verify.citation_markers.enabled,
        }

    # -- Database -------------------------------------------------------------
    if cfg:
        db_path = cfg.paths.database
        if db_path.exists():
            with db_module.session(db_path, read_only=True) as conn:
                schema_version = db_module.get_schema_version(conn)
                counts = db_module.table_counts(conn)
            report["database"] = {
                "path": str(db_path),
                "exists": True,
                "schema_version": schema_version,
                "expected_schema_version": db_module.SCHEMA_VERSION,
                "counts": counts,
            }
            if schema_version < db_module.SCHEMA_VERSION:
                report["warnings"].append(
                    f"Database schema is v{schema_version}, expected "
                    f"v{db_module.SCHEMA_VERSION}. Run `unnamed init`."
                )
        else:
            report["database"] = {"path": str(db_path), "exists": False}
            report["warnings"].append("Database not created yet. Run `unnamed init`.")

    if json_out:
        _emit_json(report)
        raise typer.Exit(code=0 if report["ok"] else 1)

    # -- Human-readable rendering --------------------------------------------
    env_table = Table(title="Environment", show_header=True, header_style="bold")
    env_table.add_column("Check")
    env_table.add_column("Status")
    env_table.add_column("Detail", overflow="fold")
    env_table.add_row(
        "Python",
        "[green]ok[/green]" if py_ok else "[red]too old[/red]",
        f"{platform.python_version()} ({sys.executable})",
    )
    env_table.add_row("Platform", "[green]ok[/green]", f"{platform.system()} {platform.machine()}")
    env_table.add_row(
        "Compute device",
        "[green]gpu[/green]" if device in ("cuda", "mps") else "[yellow]cpu[/yellow]",
        f"{device} -- {detail}",
    )
    env_table.add_row(
        "Config",
        "[green]ok[/green]" if report["config"].get("ok") else "[red]failed[/red]",
        str(cfg.source_files[0]) if cfg else "-",
    )
    if cfg:
        env_table.add_row(
            "Citation check",
            "[green]on[/green]" if cfg.verify.citation_markers.enabled else "[yellow]off[/yellow]",
            "deterministic",
        )
    console.print(env_table)

    dep_table = Table(title="Dependencies", show_header=True, header_style="bold")
    dep_table.add_column("Group")
    dep_table.add_column("Status")
    dep_table.add_column("Missing", overflow="fold")
    for group, packages in deps.items():
        missing = [pip for pip, present in packages.items() if not present]
        if not missing:
            status = "[green]complete[/green]"
        elif group == "core":
            status = "[red]incomplete[/red]"
        else:
            status = "[yellow]incomplete[/yellow]"
        dep_table.add_row(group, status, ", ".join(missing) if missing else "-")
    console.print(dep_table)

    if "database" in report:
        db_info = report["database"]
        db_table = Table(title="Database", show_header=True, header_style="bold")
        db_table.add_column("Item")
        db_table.add_column("Value", overflow="fold")
        db_table.add_row("Path", db_info["path"])
        if db_info["exists"]:
            db_table.add_row(
                "Schema version",
                f"{db_info['schema_version']} (expected {db_info['expected_schema_version']})",
            )
            for name, count in db_info["counts"].items():
                db_table.add_row(f"  {name}", str(count))
        else:
            db_table.add_row("Exists", "[yellow]no[/yellow]")
        console.print(db_table)

    # escape() so extras markers like `.[embed]` survive Rich's markup parser.
    for problem in report["problems"]:
        console.print(f"[red]problem[/red] {escape(problem)}")
    for warning in report["warnings"]:
        console.print(f"[yellow]warning[/yellow] {escape(warning)}")

    if report["ok"] and not report["warnings"]:
        console.print("[green]All checks passed.[/green]")
    elif report["ok"]:
        console.print("[green]Core checks passed[/green] with warnings above.")
    else:
        console.print("[red]Blocking problems found.[/red]")

    raise typer.Exit(code=0 if report["ok"] else 1)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #


@config_app.command("show")
def config_show(
    section: str | None = typer.Argument(None, help="Show only this top-level section."),
) -> None:
    """Print the resolved configuration after overlay merging."""
    cfg = state.config()
    data = cfg.model_dump(mode="json")
    if section:
        if section not in data:
            console.print(f"[red]Unknown section:[/red] {section}")
            console.print(f"Available: {', '.join(sorted(data))}")
            raise typer.Exit(code=1)
        data = {section: data[section]}
    _emit_json(data)


@config_app.command("validate")
def config_validate() -> None:
    """Load and validate the configuration, then exit."""
    cfg = state.config()
    console.print(f"[green]Config valid.[/green] Sources: "
                  f"{', '.join(str(p) for p in cfg.source_files)}")


# --------------------------------------------------------------------------- #
# Pipeline commands -- declared now, built as the project proceeds
# --------------------------------------------------------------------------- #


@data_app.command("download")
def data_download(
    full: bool = typer.Option(False, "--full", help="Get everything, for the training machine."),
    opinions: bool = typer.Option(False, "--opinions", help="Also get CLERC's whole opinions."),
    training: bool = typer.Option(False, "--training", help="Also get Gemma's training data."),
) -> None:
    """Download LePaRD and CLERC files into data/raw."""
    from unnamed.data.download import (
        FULL_FILES,
        GENERATOR_TRAIN_FILE,
        OPINIONS_FILE,
        SMALL_FILES,
        download_files,
    )

    cfg = state.config()
    extra = [OPINIONS_FILE] * opinions + [GENERATOR_TRAIN_FILE] * training
    files = FULL_FILES if full else [*SMALL_FILES, *extra]
    download_files(files, cfg.paths.data_raw, console.print)
    console.print("[green]Done.[/green] Next: [bold]unnamed data load[/bold]")


@data_app.command("load")
def data_load(
    full_text: bool = typer.Option(True, "--full-text/--no-full-text",
                                   help="Also fetch whole opinions from CLERC."),
) -> None:
    """Load passages into the database, then whole opinions from CLERC."""
    from unnamed.data.download import CLERC, LEPARD, local_path
    from unnamed.data.lepard import load_full_text, load_passages, open_clerc_documents

    cfg = state.config()
    raw = cfg.paths.data_raw
    rows = local_path(raw, LEPARD, cfg.data.lepard_rows)
    passages = local_path(raw, LEPARD, "passage_dict.json")
    for path in (rows, passages):
        if not path.exists():
            console.print(f"[red]Missing {path}.[/red] Run: unnamed data download")
            raise typer.Exit(code=1)

    db_module.init_db(cfg.paths.database)
    with db_module.session(cfg.paths.database) as conn:
        console.print("Loading passages...")
        console.print(load_passages(conn, rows, passages))
        if full_text:
            console.print("Reading whole opinions from CLERC. This scans a large file...")
            with open_clerc_documents(
                local_path(raw, CLERC, "collection/collection.doc.tsv.gz")
            ) as lines:
                console.print(load_full_text(
                    conn, lines, lambda found, total: console.print(f"{found}/{total} cases")
                ))


def _model_output(cfg: Config, path: Path) -> Path:
    return path if path.is_absolute() else cfg.project_root / path


@train_app.command("prepare-retriever")
def train_prepare_retriever() -> None:
    """Split LePaRD into retriever training, dev, and test pairs."""
    from unnamed.data.download import LEPARD, local_path
    from unnamed.train.retriever import prepare_pairs

    cfg = state.config()
    rows = local_path(cfg.paths.data_raw, LEPARD, cfg.data.lepard_rows)
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        counts = prepare_pairs(
            conn, rows, cfg.paths.data_processed / "retriever", cfg.train.retriever, cfg.seed
        )
    console.print(counts)


@train_app.command("mine-negatives")
def train_mine_negatives() -> None:
    """Find a close-but-wrong passage for each training pair, with an existing retriever."""
    from unnamed.rag.retriever import DenseRetriever
    from unnamed.train.retriever import mine_negatives, read_pairs

    cfg = state.config()
    rcfg = cfg.train.retriever
    folder = cfg.paths.data_processed / "retriever"
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        rows = conn.execute(
            "SELECT chunk_id, case_id, text FROM chunks ORDER BY chunk_id"
        ).fetchall()
    passages = [(row["chunk_id"], row["text"]) for row in rows]
    ranker = DenseRetriever(
        str(_model_output(cfg, rcfg.negatives_from)), passages, cfg.embedding.device,
        cfg.paths.vectors,
    )
    mined, skipped = mine_negatives(
        read_pairs(folder / "train.jsonl"),
        ranker,
        {row["chunk_id"]: row["case_id"] for row in rows},
        dict(passages),
        rcfg,
        cfg.seed,
    )
    with (folder / "train_negatives.jsonl").open("w", encoding="utf-8") as out:
        for pair in mined:
            out.write(json.dumps(pair, ensure_ascii=False) + "\n")
    console.print({"pairs_with_negative": len(mined), "skipped": skipped})


@train_app.command("retriever")
def train_retriever_cmd() -> None:
    """Fine-tune the retriever on the prepared pairs."""
    from unnamed.runs import save_run
    from unnamed.train.retriever import train_retriever

    cfg = state.config()
    rcfg = cfg.train.retriever
    pairs_file = "train_negatives.jsonl" if rcfg.hard_negatives else "train.jsonl"
    summary = train_retriever(
        rcfg.base_model or cfg.embedding.model,
        cfg.paths.data_processed / "retriever" / pairs_file,
        _model_output(cfg, cfg.train.retriever.output),
        cfg.train.retriever,
        cfg.seed,
    )
    console.print(summary)
    console.print(f"Run record: {save_run(cfg, 'train retriever', summary)}")


@train_app.command("prepare-generator")
def train_prepare_generator(
    split: str = typer.Option("train", "--split", help="CLERC generation split: train or test."),
) -> None:
    """Build Gemma training examples from CLERC, with distractors and refusals."""
    from unnamed.data.download import CLERC, local_path
    from unnamed.train.generator import prepare_examples

    cfg = state.config()
    rows = local_path(cfg.paths.data_raw, CLERC, f"generation/{split}.jsonl")
    if not rows.exists():
        console.print(f"[red]Missing {rows}.[/red] Run: unnamed data download --full")
        raise typer.Exit(code=1)
    out = cfg.paths.data_processed / "generator" / f"{split}.jsonl"
    pattern = cfg.verify.citation_markers.pattern
    questions = None
    if cfg.train.generator.context == "question":
        from unnamed.train.questions import read_questions

        path = cfg.paths.data_processed / "generator" / f"questions-{split}.jsonl"
        questions = read_questions(path)
        if not questions:
            console.print(
                f"[red]No questions in {escape(str(path))}.[/red] On a GPU machine run: "
                f"unnamed train write-questions --split {split}"
            )
            raise typer.Exit(code=1)
    console.print(
        prepare_examples(rows, out, cfg.train.generator, pattern, cfg.seed, questions)
    )


@train_app.command("write-questions")
def train_write_questions(
    split: str = typer.Option("train", "--split", help="CLERC generation split: train or test."),
    batch_size: int = typer.Option(16, "--batch-size", help="Prompts per batch."),
) -> None:
    """Have base Gemma write a plain question for each training paragraph. Needs a GPU."""
    from unnamed.data.download import CLERC, local_path
    from unnamed.rag.generate import TransformersGenerator
    from unnamed.train.questions import write_questions

    cfg = state.config()
    rows = local_path(cfg.paths.data_raw, CLERC, f"generation/{split}.jsonl")
    if not rows.exists():
        console.print(f"[red]Missing {rows}.[/red] Run: unnamed data download --training")
        raise typer.Exit(code=1)
    # Base Gemma, no adapter; questions are short.
    generation = cfg.generation.model_copy(update={"max_new_tokens": 60, "temperature": 0.0})
    generator = TransformersGenerator(generation, adapter=None)
    out = cfg.paths.data_processed / "generator" / f"questions-{split}.jsonl"
    summary = write_questions(
        rows,
        out,
        lambda prompts: generator.generate_many(prompts, batch_size),
        paragraph_chars=cfg.train.generator.context_chars,
        batch_size=batch_size * 4,
        on_progress=lambda done, total: console.print(f"{done}/{total} questions"),
    )
    console.print(summary)


def _distill_rows(cfg: Config, limit: int | None) -> list[dict[str, Any]]:
    """CLERC's training rows that have a written question, as distillation reads them."""
    from unnamed.data.download import CLERC, local_path
    from unnamed.train.questions import read_questions

    rows_path = local_path(cfg.paths.data_raw, CLERC, "generation/train.jsonl")
    folder = cfg.paths.data_processed / "generator"
    questions = read_questions(folder / "questions-train.jsonl")
    if not rows_path.exists() or not questions:
        console.print(
            "[red]Needs CLERC's training split and the written questions.[/red] Run: unnamed "
            "data download --training, then unnamed train write-questions"
        )
        raise typer.Exit(code=1)
    with rows_path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    rows = [row | {"question": questions[i]} for i, row in enumerate(rows) if i in questions]
    return rows[:limit]


@train_app.command("find-distractors")
def train_find_distractors(
    limit: int | None = typer.Option(None, "--limit", min=1, help="Use only the first N rows."),
    model: str = typer.Option(
        "artifacts/models/retriever", "--model", help="Sentence encoder for similarity."
    ),
    top_k: int = typer.Option(10, "--top-k", help="Passages kept per question."),
    out_name: str = typer.Option(
        "similar-passages.jsonl", "--out", help="File name in data/processed/generator/."
    ),
) -> None:
    """For each training question, the passages most like it from other cases: on-topic
    distractors for `train distill-answers` (train.generator.hard_distractors)."""
    from sentence_transformers import SentenceTransformer

    from unnamed.runs import save_run
    from unnamed.train.distill import find_similar, write_similar

    cfg = state.config()
    rows = _distill_rows(cfg, limit)
    encoder = SentenceTransformer(model)
    similar = find_similar(
        rows,
        lambda texts: encoder.encode(texts, batch_size=128, normalize_embeddings=True),
        top_k,
    )
    out = cfg.paths.data_processed / "generator" / out_name
    write_similar(out, similar)
    summary = {"rows": len(rows), "questions": len(similar), "model": model, "out": str(out)}
    console.print(summary)
    console.print(f"Run record: {save_run(cfg, 'train find-distractors', summary)}")


@train_app.command("distill-answers")
def train_distill_answers(
    limit: int | None = typer.Option(None, "--limit", min=1, help="Use only the first N rows."),
    batch_size: int = typer.Option(16, "--batch-size", help="Prompts per batch."),
    out_name: str = typer.Option(
        "train-distilled.jsonl", "--out", help="File name in data/processed/generator/."
    ),
) -> None:
    """Build the training set from base Gemma's own answers, kept only when their
    sources support them. Needs a GPU."""
    from unnamed.rag.generate import TransformersGenerator
    from unnamed.runs import save_run
    from unnamed.train.distill import distill, read_similar

    cfg = state.config()
    folder = cfg.paths.data_processed / "generator"
    rows = _distill_rows(cfg, limit)
    gen_cfg = cfg.train.generator
    similar = None
    if gen_cfg.hard_distractors > 0:
        path = gen_cfg.similar_passages or folder / "similar-passages.jsonl"
        if not path.exists():
            console.print(f"[red]hard_distractors needs {path}.[/red] Run: unnamed train "
                          "find-distractors")
            raise typer.Exit(code=1)
        similar = read_similar(path)
    # Base Gemma, no adapter, and not sampling, as when it answers test questions.
    generator = TransformersGenerator(
        cfg.generation.model_copy(update={"temperature": 0.0}), adapter=None
    )
    summary = distill(
        rows,
        folder / out_name,
        folder / "distill-replies.jsonl",
        lambda prompts: generator.generate_many(prompts, batch_size),
        cfg.train.generator,
        cfg.verify.citation_markers.pattern,
        cfg.seed,
        batch_size=batch_size * 4,
        on_progress=lambda done, total: console.print(f"{done}/{total} answers"),
        similar=similar,
    )
    console.print(summary)
    console.print(f"Run record: {save_run(cfg, 'train distill-answers', summary)}")


@train_app.command("generator")
def train_generator_cmd() -> None:
    """Train the Gemma 4 LoRA adapter. Needs the CUDA machine."""
    from transformers import AutoTokenizer

    from unnamed.runs import save_run
    from unnamed.train.generator import load_base_model, train_generator

    cfg = state.config()
    tokenizer = AutoTokenizer.from_pretrained(cfg.generation.model)
    model = load_base_model(cfg.generation.model, cfg.train.generator)
    summary = train_generator(
        model,
        tokenizer,
        cfg.train.generator.examples
        or cfg.paths.data_processed / "generator" / (
            "train-distilled.jsonl" if cfg.train.generator.targets == "distilled" else "train.jsonl"
        ),
        _model_output(cfg, cfg.train.generator.output),
        cfg.train.generator,
        cfg.seed,
    )
    console.print(summary)
    console.print(f"Run record: {save_run(cfg, 'train generator', summary)}")


def _minicheck_cut(cfg: Config) -> float:
    """The cut-off from the latest `eval minicheck` run, else MiniCheck's own 0.5."""
    for path in sorted((cfg.project_root / "artifacts" / "runs").glob("*eval-minicheck.json"),
                       reverse=True):
        threshold = json.loads(path.read_text(encoding="utf-8"))["results"].get("threshold")
        if threshold is not None:
            return float(threshold)
    return 0.5


@train_app.command("dpo")
def train_dpo_cmd(
    adapter: Path = typer.Option(..., "--adapter", help="The trained adapter to start from."),
    examples: Path = typer.Option(
        ..., "--examples", help="Its training file, from train distill-answers."
    ),
    out: Path = typer.Option(..., "--out", help="Where to save the new adapter."),
    samples: int = typer.Option(2, "--samples", min=1, help="Replies sampled per prompt."),
    temperature: float = typer.Option(0.8, "--temperature", min=0.01),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Use only N prompts."),
    batch_size: int = typer.Option(16, "--batch-size", help="Prompts per batch."),
    minicheck: bool = typer.Option(
        True, "--minicheck/--no-minicheck", help="Also reject replies MiniCheck finds unsupported."
    ),
    minicheck_threshold: float | None = typer.Option(
        None, "--minicheck-threshold",
        help="Default: the cut-off scripts/minicheck_eval.py chose on judged answers.",
    ),
) -> None:
    """Preference-tune a student on its own replies that the checks show are wrong
    (round 2, variant C). Needs a GPU."""
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    from unnamed.rag.generate import TransformersGenerator
    from unnamed.runs import save_run
    from unnamed.train.dpo import build_pairs, read_jsonl, train_dpo
    from unnamed.train.generator import load_base_model

    cfg = state.config()
    gen_cfg = cfg.train.generator
    pattern = cfg.verify.citation_markers.pattern
    rows = read_jsonl(examples)[:limit]
    out = _model_output(cfg, out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The student's own replies, sampled; saved, so a stopped run reuses them.
    cache = out / "replies.jsonl"
    replies: list[list[str]] = read_jsonl(cache)[0]["replies"] if cache.exists() else []
    if len(replies) != len(rows):
        generator = TransformersGenerator(
            cfg.generation.model_copy(update={"temperature": temperature}), adapter=str(adapter)
        )
        prompts = [row["prompt"] for row in rows]
        replies = [[] for _ in rows]
        for round_ in range(samples):
            for index, reply in enumerate(generator.generate_many(prompts, batch_size)):
                replies[index].append(reply)
            console.print(f"Sampled reply {round_ + 1} of {samples} for {len(rows)} prompts")
        cache.write_text(json.dumps({"replies": replies}) + "\n", encoding="utf-8")
        del generator
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Pairs: the teacher's target against a reply shown to be worse.
    verify = None
    if minicheck:
        from unnamed.verify.minicheck import MiniCheck

        checker = MiniCheck()
        cut = minicheck_threshold if minicheck_threshold is not None else _minicheck_cut(cfg)
        console.print(f"MiniCheck cut-off: {cut:.4f}")

        def verify(reply: str, sources: list[Any]) -> bool:
            passages = {source.passage_id: source.text for source in sources}
            score = checker.answer_scores([(reply, passages)], pattern)[0]
            return score is None or score >= cut

    pairs, reasons = build_pairs(rows, replies, gen_cfg, pattern, verify)
    (out / "pairs.jsonl").write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs), encoding="utf-8"
    )
    console.print({"prompts": len(rows), "pairs": len(pairs), "reasons": dict(reasons)})
    if minicheck:
        del checker
        gc.collect()
        torch.cuda.empty_cache()

    # 3. DPO from the adapter, which is also the reference.
    tokenizer = AutoTokenizer.from_pretrained(cfg.generation.model)
    model = PeftModel.from_pretrained(
        load_base_model(cfg.generation.model, gen_cfg), str(adapter), is_trainable=True
    )
    summary = train_dpo(model, tokenizer, pairs, out, gen_cfg, cfg.seed, log=console.print)
    summary |= {"prompts": len(rows), "samples": samples, "temperature": temperature,
                "minicheck": minicheck,
                "minicheck_threshold": cut if minicheck else None,
                "reasons": dict(reasons), "adapter": str(adapter)}
    console.print(summary)
    console.print(f"Run record: {save_run(cfg, 'train dpo', summary)}")


def _retrieve_for(cfg: Config, conn: Any) -> Any:
    """A function from question to search results, reusing one built retriever."""
    from unnamed.rag.results import build_results
    from unnamed.rag.retriever import build_retriever

    retriever = build_retriever(cfg, conn)
    gate = None
    if cfg.retrieval.rerank_model:
        from unnamed.rag.rerank import RelevanceGate

        gate = RelevanceGate(
            cfg.retrieval.rerank_model, cfg.retrieval.rerank_min_score, cfg.retrieval.rerank_keep
        )

    def retrieve(question: str, top_k: int | None = None) -> Any:
        hits = retriever.search(question, top_k or cfg.retrieval.top_k)
        results = build_results(conn, hits)
        return gate.filter(question, results) if gate else results

    return retrieve


@app.command("query")
def query_cmd(
    text: str = typer.Argument(..., help="Query text."),
    top_k: int | None = typer.Option(None, "--top-k", help="Override retrieval.top_k."),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable output."),
) -> None:
    """Retrieve passages without generating an answer."""
    cfg = state.config()
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        results = _retrieve_for(cfg, conn)(text, top_k)
    if json_out:
        _emit_json({"question": text, "results": [r.model_dump() for r in results]})
        return
    for result in results:
        console.print(f"[bold]#{result.rank}[/bold] {result.score:.2f} {escape(result.passage_id)}")
        console.print(escape(f"{result.case.case_name}, {result.case.reporter_cite}"))
        console.print(escape(result.text), end="\n\n")
    if not results:
        console.print("No passages found.")


def _support_check(cfg: Config) -> Any:
    """The trained support check, when it is turned on and has been trained."""
    if not cfg.verify.support_check.enabled:
        return None
    from unnamed.rag.retriever import dense_model_name
    from unnamed.verify.support_model import build_support_check

    path = cfg.verify.support_check.model
    path = path if path.is_absolute() else cfg.project_root / path
    check = build_support_check(path, dense_model_name(cfg), cfg.verify.citation_markers.pattern)
    if check is None:
        console.print(
            "[yellow]verify.support_check is on, but no trained model was found.[/yellow] "
            "Run: python scripts/support_check.py"
        )
    return check


@app.command("ask")
def ask_cmd(
    question: str = typer.Argument(..., help="Legal question in natural language."),
    retrieval: bool = typer.Option(True, "--retrieval/--no-retrieval",
                                   help="--no-retrieval is the Gemma-alone baseline."),
    checks: bool = typer.Option(True, "--checks/--no-checks",
                                help="--no-checks shows answers the checks reject."),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable output."),
) -> None:
    """Answer a question from retrieved passages, or refuse."""
    from unnamed.rag.generate import GeneratorError, build_generator
    from unnamed.rag.pipeline import answer_question
    from unnamed.verify.overruled import overruled_for

    cfg = state.config()
    generator = build_generator(cfg)
    if generator is None:
        console.print(
            "[red]No model is set up.[/red] Set generation.backend, or use "
            "-e config/experiments/local_server.yaml with a model server running."
        )
        raise typer.Exit(code=1)
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        retrieve = _retrieve_for(cfg, conn) if retrieval else None
        try:
            result = answer_question(
                question,
                generator,
                retrieve,
                refusal=cfg.train.generator.refusal,
                marker_pattern=cfg.verify.citation_markers.pattern,
                use_checks=checks and retrieval and cfg.verify.citation_markers.enabled,
                supported=_support_check(cfg),
                overruled=overruled_for(cfg, conn),
                prompt_style=cfg.generation.prompt,
                verify=cfg.generation.verify,
            )
        except GeneratorError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(code=1) from exc
    if json_out:
        _emit_json(result.model_dump(exclude={"raw_answer"}))
        return
    console.print(f"[bold]{result.status}[/bold]")
    blocked_note = "The answer failed the source checks, so it isn't shown."
    console.print(escape(result.answer or blocked_note))
    for problem in result.problems:
        note = (
            "the trained check found it isn't supported by what it cites"
            if problem.kind == "unsupported" else problem.text
        )
        console.print(f"[yellow]{problem.kind}[/yellow] {escape(note)}")
    for source in result.sources:
        year = (source.case.decision_date or "")[:4]
        line = f"[{source.passage_id}] {source.case.case_name}"
        console.print(escape(f"{line} ({year})" if year else line))
    if result.status == "answered" and result.newest_source_year:
        console.print(
            f"[yellow]Newest source: {result.newest_source_year}.[/yellow] Later decisions may "
            "have changed this law; the checks can't tell."
        )


@eval_app.command("retrieval")
def eval_retrieval(
    split: str = typer.Option("dev", "--split", help="dev or test."),
    model: list[str] | None = typer.Option(
        None, "--model", help="Dense model to score; defaults to the base and trained models."
    ),
    hybrid: bool = typer.Option(
        False, "--hybrid", help="Also score each dense model fused with BM25."
    ),
) -> None:
    """Score Recall@k for BM25 and dense retrievers on the held-out pairs."""
    from unnamed.eval.retrieval import recall_at_k, reciprocal_rank_fusion
    from unnamed.rag.bm25 import Bm25Index
    from unnamed.rag.retriever import DenseRetriever
    from unnamed.runs import save_run
    from unnamed.train.retriever import read_pairs

    cfg = state.config()
    pairs = read_pairs(cfg.paths.data_processed / "retriever" / f"{split}.jsonl")
    queries = [pair["query"] for pair in pairs]
    gold = [pair["passage_id"] for pair in pairs]
    ks = cfg.eval.recall_at_k
    top = max(ks)

    with db_module.session(cfg.paths.database, read_only=True) as conn:
        rows = conn.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id").fetchall()
    passages = [(row["chunk_id"], row["text"]) for row in rows]

    bm25 = Bm25Index(passages, cfg.retrieval.stopwords)
    # Deeper lists for fusion, so a passage just below the cut can still be lifted into it.
    depth = max(top, 100) if hybrid else top
    bm25_ranked = [[hit for hit, _ in bm25.search(query, depth)] for query in queries]
    scores = {"bm25": recall_at_k((ranked[:top] for ranked in bm25_ranked), gold, ks)}
    trained = _model_output(cfg, cfg.train.retriever.output)
    names = model or [cfg.embedding.model, *([str(trained)] if trained.exists() else [])]
    for name in names:
        ranker = DenseRetriever(name, passages, cfg.embedding.device, cfg.paths.vectors)
        dense_ranked = ranker.rank_all(queries, depth)
        scores[name] = recall_at_k((ranked[:top] for ranked in dense_ranked), gold, ks)
        if hybrid:
            fused = (
                reciprocal_rank_fusion([lexical, dense], top=top)
                for lexical, dense in zip(bm25_ranked, dense_ranked, strict=True)
            )
            scores[f"hybrid: bm25 + {name}"] = recall_at_k(fused, gold, ks)

    table = Table(title=f"Retrieval on {split} ({len(pairs)} queries)", header_style="bold")
    table.add_column("Retriever", overflow="fold")
    for k in ks:
        table.add_column(f"Recall@{k}", justify="right")
    for name, result in scores.items():
        table.add_row(name, *[f"{result[f'recall@{k}']:.3f}" for k in ks])
    console.print(table)
    record = save_run(
        cfg, "eval retrieval", {"split": split, "queries": len(pairs), "scores": scores}
    )
    console.print(f"Run record: {record}")


@eval_app.command("generation")
def eval_generation(
    arms: str = typer.Option("alone,rag,full", "--arms", help="Comma-separated arms to run."),
    split: str | None = typer.Option("test", "--split", help="Question split: dev or test."),
    questions: Path | None = typer.Option(None, "--questions",
                                          help="Override eval.questions_path."),
    sample: int | None = typer.Option(None, "--sample", help="Override eval.generation_sample."),
    label: str = typer.Option("untrained", "--label",
                              help="Name for this model setup, used when comparing runs."),
    sources: str = typer.Option(
        "retrieved", "--sources",
        help="retrieved; irrelevant: each question gets an unrelated question's results; "
        "near-miss: answerable questions only, with the cases that answer them removed.",
    ),
) -> None:
    """Measure refusals and unsupported sources, and save answers for hand-judging."""
    from unnamed.data.download import LEPARD, local_path
    from unnamed.eval.generation import (
        ARMS,
        irrelevant_sources,
        known_citations,
        run_questions,
        summarize,
        without_answer_cases,
    )
    from unnamed.eval.gold import is_answerable, load_questions
    from unnamed.rag.generate import GeneratorError, build_generator
    from unnamed.runs import save_run
    from unnamed.verify.overruled import overruled_for

    cfg = state.config()
    names = [name.strip() for name in arms.split(",")]
    if sources not in {"retrieved", "irrelevant", "near-miss"}:
        console.print("[red]--sources must be retrieved, irrelevant, or near-miss.[/red]")
        raise typer.Exit(code=1)
    unknown = [name for name in names if name not in ARMS]
    if unknown:
        console.print(f"[red]Unknown arms: {unknown}.[/red] Choose from {sorted(ARMS)}")
        raise typer.Exit(code=1)
    generator = build_generator(cfg)
    if generator is None:
        console.print("[red]No model is set up.[/red] Set generation.backend.")
        raise typer.Exit(code=1)
    path = questions or cfg.eval.questions_path
    try:
        chosen = load_questions(path, split)[: sample or cfg.eval.generation_sample]
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    if sources == "near-miss":
        chosen = [question for question in chosen if is_answerable(question)]

    known = known_citations(local_path(cfg.paths.data_raw, LEPARD, cfg.data.lepard_rows))
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        try:
            retrieve = _retrieve_for(cfg, conn)
            if sources == "irrelevant":
                retrieve = irrelevant_sources(chosen, retrieve, cfg.seed)
            elif sources == "near-miss":
                top_k = cfg.retrieval.top_k
                retrieve = without_answer_cases(chosen, retrieve, top_k, depth=top_k * 5)
            started = time.monotonic()
            items = run_questions(
                chosen,
                names,
                generator,
                retrieve,
                known,
                refusal=cfg.train.generator.refusal,
                marker_pattern=cfg.verify.citation_markers.pattern,
                on_item=lambda q, arm, status: console.print(
                    f"{arm:6} {status:9} {escape(q[:60])}"
                ),
                overruled=overruled_for(cfg, conn),
                prompt_style=cfg.generation.prompt,
                verify=cfg.generation.verify,
            )
        except GeneratorError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(code=1) from exc
    for item in items:
        item["run_label"] = f"{label}/{item['arm']}"
    summary = summarize(items)
    _emit_json(summary)
    seconds = time.monotonic() - started
    payload = {
        "label": label,
        "split": split,
        "questions": str(path),
        "sources": sources,
        "model": cfg.generation.model,
        "adapter": cfg.generation.adapter,
        # Wall time for the answers, after the model loaded; the retriever's searches too.
        "seconds": round(seconds, 1),
        "seconds_per_answer": round(seconds / max(len(items), 1), 2),
        "summary": summary,
        "items": items,
    }
    console.print(f"Run record: {save_run(cfg, 'eval generation', payload)}")


@eval_app.command("judging-sheet")
def eval_judging_sheet(
    runs: list[Path] = typer.Argument(..., help="Run records from eval generation."),
    out: Path = typer.Option(Path("artifacts/judging/sheet.csv"), "--out", help="Sheet to write."),
) -> None:
    """Combine runs into one blind spreadsheet for judging wrong claims."""
    from unnamed.eval.generation import write_judging_sheet

    cfg = state.config()
    if out.exists():
        console.print(f"[red]{escape(str(out))} exists.[/red] It may hold judgments; use --out.")
        raise typer.Exit(code=1)
    items = [
        item
        for run in runs
        for item in json.loads(run.read_text(encoding="utf-8"))["results"]["items"]
    ]
    key = out.with_suffix(".key.json")
    count = write_judging_sheet(items, out, key, cfg.seed)
    console.print(f"{count} answers to judge in {escape(str(out))}. See docs/judging.md.")
    console.print(f"Don't open {escape(str(key))} until judging is done.")


_JUDGMENT_KEYS = {"c": "correct", "p": "partial", "w": "wrong"}


@eval_app.command("judge")
def eval_judge(
    sheet: Path = typer.Argument(..., help="The judging sheet to fill in."),
    judge: str = typer.Option(..., "--judge", help="Your name or initials, recorded on each row."),
    limit: int | None = typer.Option(
        None, "--limit", min=1,
        help="Only the first N distinct answers, for the agreement step.",
    ),
) -> None:
    """Judge a sheet one answer at a time. Saves after each answer, so you can stop
    and pick up later. An answer that appears on several rows is judged once."""
    from unnamed.eval.judging import group_rows, read_sheet, record, split_sources, write_sheet

    cfg = state.config()
    try:
        rows = read_sheet(sheet)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    groups = group_rows(rows)[:limit]
    pending = [group for group in groups if not group.judged]
    console.print(
        f"{len(groups)} distinct answers on {sum(len(g.rows) for g in groups)} rows; "
        f"{len(groups) - len(pending)} already judged. Rules: docs/judging.md."
    )

    def plain(text: str) -> None:
        console.print(text, markup=False, highlight=False)

    done = 0
    for number, group in enumerate(pending, 1):
        cited, others = split_sources(
            group.sources, group.answer, cfg.verify.citation_markers.pattern
        )
        console.rule(f"Answer {number} of {len(pending)} left")
        console.print("[bold]Question[/bold]")
        plain(group.question)
        console.print("\n[bold]Answer[/bold]")
        plain(group.answer)
        if cited:
            console.print("\n[bold]Sources it cites[/bold]")
            plain("\n\n".join(cited))
        if others:
            console.print(
                f"\n[bold]Other sources[/bold] ({len(others)}; s shows them in full)"
                if cited else "\n[bold]Sources[/bold]"
            )
            plain("\n".join(block.splitlines()[0] for block in others) if cited
                  else "\n\n".join(others))
        choice = ""
        while True:
            choice = typer.prompt(
                "c = correct, p = partial, w = wrong, s = show every source, "
                "k = skip, q = save and quit"
            ).strip().lower()
            if choice == "s":
                plain("\n\n".join(others))
            elif choice in {"k", "q"}:
                break
            elif _JUDGMENT_KEYS.get(choice, choice) in _JUDGMENT_KEYS.values():
                note = typer.prompt("Note (Enter for none)", default="", show_default=False)
                record(group, _JUDGMENT_KEYS.get(choice, choice), judge, note.strip())
                write_sheet(sheet, rows)
                done += 1
                break
            else:
                console.print("[yellow]Type c, p, w, s, k, or q.[/yellow]")
        if choice == "q":
            break
    left = sum(not group.judged for group in groups)
    console.print(
        f"Judged {done} now; {left} of {len(groups)} left. Saved to {escape(str(sheet))}."
    )


@eval_app.command("score-judgments")
def eval_score_judgments(
    sheets: list[Path] = typer.Argument(..., help="The filled-in judging sheets."),
) -> None:
    """Turn filled-in judging sheets into wrong-claim rates, in one run record."""
    from unnamed.eval.generation import score_judgments
    from unnamed.runs import save_run

    cfg = state.config()
    scores: dict[str, Any] = {}
    try:
        for sheet in sheets:
            scores |= score_judgments(sheet, sheet.with_suffix(".key.json"))
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    _emit_json({arm: {k: v for k, v in s.items() if k != "by_question"}
                for arm, s in scores.items()})
    console.print(f"Run record: {save_run(cfg, 'eval score-judgments', scores)}")


@eval_app.command("agreement")
def eval_agreement(
    first: Path = typer.Argument(..., help="One judge's copy of the sheet."),
    second: Path = typer.Argument(..., help="The other judge's copy of the same sheet."),
) -> None:
    """Agreement between two judges on the rows both judged, as Cohen's kappa."""
    from unnamed.eval.generation import judge_agreement
    from unnamed.runs import save_run

    cfg = state.config()
    try:
        result = judge_agreement(first, second)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    _emit_json(result)
    if result["items"] == 0:
        console.print("[yellow]No row was judged in both sheets.[/yellow]")
        raise typer.Exit(code=1)
    console.print(f"Run record: {save_run(cfg, 'eval agreement', result)}")


def _question_retrievers(cfg: Config, conn: Any) -> dict[str, Any]:
    """BM25, plus the trained retriever when this machine can run it."""
    from unnamed.rag.retriever import build_retriever

    retrievers = {"BM25": build_retriever(cfg.model_copy(update={
        "retrieval": cfg.retrieval.model_copy(update={"mode": "bm25"})}), conn)}
    try:
        retrievers["trained"] = build_retriever(cfg.model_copy(update={
            "retrieval": cfg.retrieval.model_copy(update={"mode": "dense"})}), conn)
    except Exception as exc:  # Any failure to load it leaves BM25, which is announced.
        console.print(f"[yellow]Trained retriever unavailable, BM25 only:[/yellow] {exc}")
    return retrievers


def _show_candidates(candidates: list[Any], start: int) -> None:
    for number, candidate in enumerate(candidates, start):
        console.print(
            f"[bold]{number:>2}[/bold] {escape(candidate.line())}  "
            f"[dim](found by {', '.join(candidate.found_by)})[/dim]"
        )
        if candidate.passage:
            console.print(f"     [dim]{escape(candidate.passage[:200])}[/dim]")


@eval_app.command("add-questions")
def eval_add_questions(
    questions: Path | None = typer.Option(None, "--questions",
                                          help="Override eval.questions_path."),
) -> None:
    """Write test questions, choosing each one's cases from what search finds."""
    from unnamed.eval.questions import (
        append_record,
        candidate_cases,
        find_cases,
        next_id,
        normalize,
        read_records,
    )

    cfg = state.config()
    path = questions or cfg.eval.questions_path
    records = read_records(path)
    if any(record.get("split") for record in records):
        console.print(
            "[yellow]This set is already split. New questions get no split, and "
            "re-splitting moves questions between dev and test.[/yellow]"
        )
    console.print(
        "Type a question in plain language, or press Enter to stop. For each one, pick "
        "the cases that answer it by number (1,3), or type [bold]none[/bold] if the "
        "cases here can't answer it, [bold]find NAME[/bold] to look a case up by name, "
        "or [bold]skip[/bold]."
    )
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        retrievers = _question_retrievers(cfg, conn)
        while True:
            text = typer.prompt("\nQuestion", default="", show_default=False).strip()
            if not text:
                break
            if normalize(text) in {normalize(r.get("question", "")) for r in records}:
                console.print("[yellow]That question is already in the set.[/yellow]")
                continue
            candidates = candidate_cases(text, retrievers, conn, cfg.retrieval.top_k)
            _show_candidates(candidates, 1)
            while True:
                answer = typer.prompt("Cases", default="", show_default=False).strip()
                if answer.lower().startswith("find "):
                    found = find_cases(conn, answer[5:])
                    _show_candidates(found, len(candidates) + 1)
                    candidates += found
                    if not found:
                        console.print("No case by that name.")
                    continue
                if answer.lower() in {"skip", "none"}:
                    break
                try:
                    picks = sorted({int(part) for part in answer.replace(" ", "").split(",")})
                except ValueError:
                    picks = []
                if picks and all(1 <= pick <= len(candidates) for pick in picks):
                    break
                console.print(
                    f"Enter numbers from 1 to {len(candidates)}, none, find, or skip."
                )
            if answer.lower() == "skip":
                continue
            relevant = [] if answer.lower() == "none" else [
                candidates[pick - 1].case_id for pick in picks
            ]
            record = {"id": next_id(records), "question": text, "relevant_case_ids": relevant}
            append_record(path, record)
            records.append(record)
            answerable = sum(bool(r.get("relevant_case_ids")) for r in records)
            console.print(
                f"Saved {record['id']}. {len(records)} questions: {answerable} answerable, "
                f"{len(records) - answerable} unanswerable."
            )
    console.print(f"Questions are in {escape(str(path))}.")
    console.print("Check them with: unnamed eval check-questions")


@eval_app.command("check-questions")
def eval_check_questions(
    questions: Path | None = typer.Option(None, "--questions",
                                          help="Override eval.questions_path."),
) -> None:
    """Check the question set for errors before running experiments."""
    from unnamed.eval.questions import check_questions

    cfg = state.config()
    path = questions or cfg.eval.questions_path
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        report = check_questions(path, conn)
    console.print(report["counts"])
    for warning in report["warnings"]:
        console.print(f"[yellow]warning[/yellow] {escape(warning)}")
    for error in report["errors"]:
        console.print(f"[red]error[/red] {escape(error)}")
    if report["errors"]:
        raise typer.Exit(code=1)
    console.print("[green]No errors.[/green]")


@eval_app.command("split-gold")
def eval_split_gold(
    questions: Path | None = typer.Option(None, "--questions",
                                          help="Override eval.questions_path."),
    force: bool = typer.Option(False, "--force",
                               help="Recompute even if a split is already recorded."),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable output."),
) -> None:
    """Assign each gold question to the dev or test split, once, in the file.

    Stratified over answerability and derived from the global seed, so the
    assignment is deterministic. The split is written into the JSONL rather
    than computed on the fly: tuning (dev) and reported metrics (test) must be
    provably disjoint.
    """
    from unnamed.eval.gold import split_gold

    cfg = state.config()
    path = questions or cfg.eval.questions_path
    try:
        summary = split_gold(
            path,
            dev_fraction=cfg.eval.split_seed_fraction,
            seed=cfg.seed,
            force=force,
        )
    except FileNotFoundError:
        console.print(f"[red]Gold question file not found:[/red] {path}")
        raise typer.Exit(code=1) from None
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    if json_out:
        _emit_json(summary)
        return
    table = Table(title="Gold split", show_header=True, header_style="bold")
    table.add_column("Stratum")
    table.add_column("dev", justify="right")
    table.add_column("test", justify="right")
    for stratum, counts in summary["strata"].items():
        table.add_row(stratum, str(counts["dev"]), str(counts["test"]))
    table.add_row("[bold]total[/bold]", str(summary["dev"]), str(summary["test"]))
    console.print(table)
    console.print(f"Written back to {summary['path']}")


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Address to listen on."),
    port: int = typer.Option(8000, "--port", help="API port."),
) -> None:
    """Start the API, and the React GUI if it has been built."""
    if not _module_available("uvicorn"):
        console.print(escape("Install the API first: pip install -e '.[api]'"))
        raise typer.Exit(code=1)
    import uvicorn

    if state.experiment:
        os.environ["UNNAMED_OVERLAY"] = str(state.experiment)
    uvicorn.run("unnamed.api.app:app", host=host, port=port)


@app.command("disclaimer")
def disclaimer_cmd() -> None:
    """Print the standing disclaimer carried by every user-facing output."""
    console.print(Panel(DISCLAIMER, title="Disclaimer", border_style="yellow"))


if __name__ == "__main__":
    app()
