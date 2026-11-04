"""HTTP API behind the React GUI.

The GUI only talks to these routes. A machine with no model set up says so
rather than returning a made-up answer, and an answer the checks reject is never
sent, not even inside the response.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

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
        return answer_question(
            request.question,
            model,
            lambda question: _search(cfg, question),
            refusal=cfg.train.generator.refusal,
            marker_pattern=cfg.verify.citation_markers.pattern,
            use_checks=cfg.verify.citation_markers.enabled,
        )
    except GeneratorError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="The database has not been set up.") from exc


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
