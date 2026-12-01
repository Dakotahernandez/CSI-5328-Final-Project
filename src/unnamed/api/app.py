"""HTTP API behind the React GUI.

The GUI only talks to these routes. A machine with no model set up says so
rather than returning a made-up answer. An answer the checks reject is never sent:
only the citations and quotes that failed are, labeled as failures.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from unnamed import DISCLAIMER, __version__
from unnamed import db as db_module
from unnamed.config import PROJECT_ROOT, Config, load_config
from unnamed.rag.generate import Generator, GeneratorError, build_generator
from unnamed.rag.pipeline import AnswerResult, answer_question
from unnamed.rag.results import CaseDetail, SearchResponse, SearchResult, build_results, get_case
from unnamed.rag.retriever import Retriever, build_retriever

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

app = FastAPI(title="Unnamed", version=__version__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def config() -> Config:
    return load_config(overlay=os.environ.get("UNNAMED_OVERLAY") or None)


@lru_cache(maxsize=1)
def _retriever(signature: str, passages: int) -> Retriever:
    """Built once per setup and database, because building reads every passage."""
    cfg = Config.model_validate_json(signature)
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        return build_retriever(cfg, conn)


def _search(cfg: Config, question: str) -> list[SearchResult]:
    signature = cfg.model_dump_json()
    with db_module.session(cfg.paths.database, read_only=True) as conn:
        passages = db_module.table_counts(conn)["chunks"]
        retriever = _retriever(signature, passages)
        return build_results(conn, retriever.search(question, cfg.retrieval.top_k))


@lru_cache(maxsize=1)
def _cached_generator(signature: str) -> Generator | None:
    return build_generator(Config.model_validate_json(signature))


def generator(cfg: Annotated[Config, Depends(config)]) -> Generator | None:
    return _cached_generator(cfg.model_dump_json())


def _overruled(cfg: Config) -> dict[str, str]:
    """Overruled cases to block; none when the database has no overruled table."""
    from unnamed.verify.overruled import overruled_for

    with db_module.session(cfg.paths.database, read_only=True) as conn:
        return overruled_for(cfg, conn)


@lru_cache(maxsize=1)
def _support_check(signature: str) -> Any:
    """The trained support check, when it is turned on and has been trained."""
    cfg = Config.model_validate_json(signature)
    if not cfg.verify.support_check.enabled:
        return None
    from unnamed.rag.retriever import dense_model_name
    from unnamed.verify.support_model import build_support_check

    path = cfg.verify.support_check.model
    path = path if path.is_absolute() else PROJECT_ROOT / path
    return build_support_check(path, dense_model_name(cfg), cfg.verify.citation_markers.pattern)


def _public(result: AnswerResult) -> AnswerResult:
    """What a person may see: no raw answer, and no answer text inside a problem."""
    problems = [
        problem.model_copy(update={"text": ""}) if problem.kind == "no_citation" else problem
        for problem in result.problems
    ]
    return result.model_copy(update={"raw_answer": None, "problems": problems})


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__, "disclaimer": DISCLAIMER}


@app.post("/api/ask", response_model=AnswerResult, response_model_exclude={"raw_answer"})
def ask(
    request: AskRequest,
    cfg: Annotated[Config, Depends(config)],
    model: Annotated[Generator | None, Depends(generator)],
) -> AnswerResult:
    if model is None:
        raise HTTPException(status_code=503, detail="No answering model is set up on this machine.")
    try:
        return _public(answer_question(
            request.question,
            model,
            lambda question: _search(cfg, question),
            refusal=cfg.train.generator.refusal,
            marker_pattern=cfg.verify.citation_markers.pattern,
            use_checks=cfg.verify.citation_markers.enabled,
            supported=_support_check(cfg.model_dump_json()),
            overruled=_overruled(cfg),
        ))
    except GeneratorError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="The database has not been set up.") from exc


class ArmAnswer(BaseModel):
    arm: str
    result: AnswerResult


class CompareResponse(BaseModel):
    question: str
    arms: list[ArmAnswer]


# The three ways the report compares: the model alone, standard RAG, and the full system.
COMPARE_ARMS = (("alone", False, False), ("rag", True, False), ("full", True, True))


@app.post(
    "/api/compare",
    response_model=CompareResponse,
    response_model_exclude={"arms": {"__all__": {"result": {"raw_answer"}}}},
)
def compare(
    request: AskRequest,
    cfg: Annotated[Config, Depends(config)],
    model: Annotated[Generator | None, Depends(generator)],
) -> CompareResponse:
    """One question through each arm. Slow: the model writes three answers."""
    if model is None:
        raise HTTPException(status_code=503, detail="No answering model is set up on this machine.")
    sources = _search(cfg, request.question)
    overruled = _overruled(cfg)
    arms: list[ArmAnswer] = []
    try:
        for name, retrieval, checks in COMPARE_ARMS:
            result = answer_question(
                request.question,
                model,
                (lambda _question: sources) if retrieval else None,
                refusal=cfg.train.generator.refusal,
                marker_pattern=cfg.verify.citation_markers.pattern,
                use_checks=checks,
                overruled=overruled,
            )
            arms.append(ArmAnswer(arm=name, result=_public(result)))
    except GeneratorError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return CompareResponse(question=request.question, arms=arms)


@app.get("/api/results")
def results(cfg: Annotated[Config, Depends(config)]) -> dict[str, Any]:
    """Headline numbers from the saved run records, newest first."""
    from unnamed.runs import list_runs

    def read(path: Path) -> dict[str, Any]:
        record = json.loads(path.read_text(encoding="utf-8"))
        return {"run_id": record["run_id"], "created_at": record["created_at"],
                **record["results"]}

    generation = []
    for path in list_runs(cfg, "eval generation"):
        record = read(path)
        record.pop("items", None)
        generation.append(record)
    return {
        "retrieval": [read(path) for path in list_runs(cfg, "eval retrieval")],
        "generation": generation,
        "training": [
            {"command": command, **read(path)}
            for command in ("train retriever", "train generator")
            for path in list_runs(cfg, command)
        ],
    }


@app.post("/api/search", response_model=SearchResponse)
def search(request: SearchRequest, cfg: Annotated[Config, Depends(config)]) -> SearchResponse:
    try:
        results = _search(cfg, request.question)
    except ImportError as exc:
        raise HTTPException(
            status_code=501, detail="Dense search needs the embed packages installed."
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="The database has not been set up.") from exc
    return SearchResponse(question=request.question, results=results)


@app.get("/api/cases/{case_id}", response_model=CaseDetail)
def read_case(case_id: str, cfg: Annotated[Config, Depends(config)]) -> CaseDetail:
    try:
        with db_module.session(cfg.paths.database, read_only=True) as conn:
            case = get_case(conn, case_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="The database has not been set up.") from exc
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return case


def mount_frontend(target: FastAPI, dist: Path) -> None:
    """Serve the built GUI at ``/``, if it has been built.

    Must run after the API routes are declared, because the mount catches
    every path that no earlier route claimed.
    """
    if dist.is_dir():
        target.mount("/", StaticFiles(directory=dist, html=True), name="frontend")


mount_frontend(app, FRONTEND_DIST)
