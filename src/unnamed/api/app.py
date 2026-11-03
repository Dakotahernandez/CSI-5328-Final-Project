"""HTTP API behind the React GUI.

The GUI only talks to these routes. Searching and answering are not wired up
until the retriever, generator, and source checks exist, so those routes say so
plainly rather than returning made-up results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from unnamed import DISCLAIMER, __version__
from unnamed import db as db_module
from unnamed.config import PROJECT_ROOT, load_config
from unnamed.rag.results import CaseDetail, SearchResponse, get_case

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

app = FastAPI(title="Unnamed", version=__version__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def database_path() -> Path:
    return load_config().paths.database


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__, "disclaimer": DISCLAIMER}


@app.post("/api/ask")
def ask(request: AskRequest) -> None:
    raise HTTPException(status_code=501, detail="Answering is not built yet.")


@app.post("/api/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    raise HTTPException(status_code=501, detail="Search is not built yet.")


@app.get("/api/cases/{case_id}", response_model=CaseDetail)
def read_case(case_id: str, path: Annotated[Path, Depends(database_path)]) -> CaseDetail:
    try:
        with db_module.session(path, read_only=True) as conn:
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
