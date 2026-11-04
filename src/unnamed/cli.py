"""Unnamed command-line interface.

``init``, ``doctor``, ``config``, and ``eval split-gold`` are implemented. The
remaining commands are declared with their real signatures but exit with a
clear "not yet built" message, so ``--help`` documents the whole pipeline.
"""

from __future__ import annotations

import importlib.util
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import typer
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
data_app = typer.Typer(name="data", help="Download and load datasets.", no_args_is_help=True)
eval_app = typer.Typer(name="eval", help="Evaluation harness.", no_args_is_help=True)
index_app = typer.Typer(name="index", help="Vector index management.", no_args_is_help=True)
config_app = typer.Typer(name="config", help="Inspect and validate configuration.",
                         no_args_is_help=True)
app.add_typer(data_app)
app.add_typer(eval_app)
app.add_typer(index_app)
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

    def reset(self, config_path: Path, experiment: Path | None) -> None:
        """Re-arm for a fresh invocation.

        ``state`` is module-level, so a cached Config would leak between
        invocations whenever the app is driven more than once in a single
        process -- the test runner does that.
        """
        self.config_path = config_path
        self.experiment = experiment
        self.overrides = {}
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


def _not_built(command: str, note: str) -> None:
    """Uniform exit for commands that have not been built yet."""
    console.print(
        Panel(
            f"[yellow]{command}[/yellow] is not implemented yet.\n\n{note}",
            title="Not yet built",
            border_style="yellow",
        )
    )
    raise typer.Exit(code=2)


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
    version: bool = typer.Option(False, "--version", help="Print version and exit."),
) -> None:
    """Global options applied to every subcommand."""
    if version:
        console.print(f"unnamed {__version__}")
        raise typer.Exit()
    state.reset(config, experiment)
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
        ("faiss", "faiss-cpu"),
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

    # -- Profiles --------------------------------------------------------------
    if cfg:
        from unnamed.embed import profiles as _profiles

        report["profiles"] = {
            "chunk_profile": _profiles.compute_chunk_profile(cfg.chunking),
            "embed_profile": _profiles.compute_embed_profile(cfg.embedding),
        }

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
            "Chunk profile",
            "[green]derived[/green]",
            report["profiles"]["chunk_profile"],
        )
        env_table.add_row(
            "Embed profile",
            "[green]derived[/green]",
            report["profiles"]["embed_profile"],
        )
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
) -> None:
    """Download LePaRD and CLERC files into data/raw."""
    from unnamed.data.download import FULL_FILES, SMALL_FILES, download_files

    cfg = state.config()
    files = FULL_FILES if full else SMALL_FILES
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


@app.command("embed")
def embed_cmd(
    force_rebuild: bool = typer.Option(False, "--force-rebuild", help="Ignore the manifest."),
    model: str | None = typer.Option(None, "--model", help="Override embedding.model."),
) -> None:
    """Chunk cases and embed them, skipping chunks already in the manifest."""
    _not_built("embed", "Builds embed/{chunker,embedder,manifest}.py.")


@index_app.command("build")
def index_build(
    type_: str | None = typer.Option(None, "--type", help="hnsw or ivf; overrides index.type."),
) -> None:
    """Build the FAISS index from stored vectors."""
    _not_built("index build", "Builds embed/index.py.")


@app.command("query")
def query_cmd(
    text: str = typer.Argument(..., help="Query text."),
    top_k: int | None = typer.Option(None, "--top-k", help="Override retrieval.top_k."),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable output."),
) -> None:
    """Retrieve passages without generating an answer."""
    _not_built("query", "Builds rag/retriever.py.")


@app.command("ask")
def ask_cmd(
    question: str = typer.Argument(..., help="Legal question in natural language."),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable output."),
) -> None:
    """Answer a question from retrieved passages, or refuse."""
    _not_built("ask", "Builds rag/{prompts,generate}.py and verify/checks.py.")


@eval_app.command("retrieval")
def eval_retrieval(
    questions: Path | None = typer.Option(None, "--questions",
                                          help="Override eval.questions_path."),
) -> None:
    """Score retrieval against the gold question set."""
    _not_built("eval retrieval", "Builds eval/retrieval.py plus the gold set.")


@eval_app.command("generation")
def eval_generation(
    sample: int | None = typer.Option(None, "--sample", help="Override eval.generation_sample."),
) -> None:
    """Measure fake-citation, wrong-claim, and refusal rates."""
    _not_built("eval generation", "Builds eval/generation.py.")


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

    uvicorn.run("unnamed.api.app:app", host=host, port=port)


@app.command("disclaimer")
def disclaimer_cmd() -> None:
    """Print the standing disclaimer carried by every user-facing output."""
    console.print(Panel(DISCLAIMER, title="Disclaimer", border_style="yellow"))


if __name__ == "__main__":
    app()
