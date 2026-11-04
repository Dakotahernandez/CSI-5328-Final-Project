"""HTTP API behind the React GUI.

The GUI only talks to these routes. Search runs on BM25 for now. Answering is not
wired up until the generator and source checks exist, so that route says so
plainly rather than returning a made-up answer.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from unnamed import DISCLAIMER, __version__
from unnamed import db as db_module
from unnamed.config import PROJECT_ROOT, Config, load_config
from unnamed.rag.results import CaseDetail, SearchResponse, build_results, get_case

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

app = FastAPI(title="Unnamed", version=__version__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def config() -> Config:
    return load_config()


@lru_cache(maxsize=1)
def _bm25_index(path: Path, passages: int):
    """Built once per database contents, because building scans every passage."""
    from unnamed.rag.bm25 import Bm25Index

    with db_module.session(path, read_only=True) as conn:
        return Bm25Index.from_database(conn)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__, "disclaimer": DISCLAIMER}


@app.post("/api/ask")
def ask(request: AskRequest) -> None:
    raise HTTPException(status_code=501, detail="Answering is not built yet.")


@app.post("/api/search", response_model=SearchResponse)
def search(request: SearchRequest, cfg: Annotated[Config, Depends(config)]) -> SearchResponse:
    if cfg.retrieval.mode != "bm25":
        raise HTTPException(status_code=501, detail="The trained retriever is not built yet.")
    path = cfg.paths.database
    try:
        with db_module.session(path, read_only=True) as conn:
            passages = db_module.table_counts(conn)["chunks"]
            index = _bm25_index(path, passages)
            hits = index.search(request.question, cfg.retrieval.top_k)
            results = build_results(conn, hits)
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
