"""HTTP API behind the React GUI.

The GUI only talks to these routes. Answering is not wired up until the
retriever, generator, and source checks exist, so ``/api/ask`` says so plainly
rather than returning a made-up answer.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from unnamed import DISCLAIMER, __version__
from unnamed.config import PROJECT_ROOT

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

app = FastAPI(title="Unnamed", version=__version__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__, "disclaimer": DISCLAIMER}


@app.post("/api/ask")
def ask(request: AskRequest) -> None:
    raise HTTPException(status_code=501, detail="Answering is not built yet.")


def mount_frontend(target: FastAPI, dist: Path) -> None:
    """Serve the built GUI at ``/``, if it has been built.

    Must run after the API routes are declared, because the mount catches
    every path that no earlier route claimed.
    """
    if dist.is_dir():
        target.mount("/", StaticFiles(directory=dist, html=True), name="frontend")


mount_frontend(app, FRONTEND_DIST)
