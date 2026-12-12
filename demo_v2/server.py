"""Demo v2 server.  Run:  python -m demo_v2   (opens http://127.0.0.1:8600)"""

from __future__ import annotations

import logging
import os
import threading
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from demo_v2.engine import engine, truth
from demo_v2.labels import DATASETS

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="CAC demo v2", docs_url=None, redoc_url=None)


class ScoreIn(BaseModel):
    ds: str
    base: list[float]
    edit: list[float]


class AdviseIn(BaseModel):
    ds: str
    base: list[float]
    method: str
    record: int | None = None


def _eng(ds: str):
    try:
        return engine(ds)
    except KeyError as exc:
        raise HTTPException(404, f"unknown dataset {ds}") from exc


def _vec(e, values: list[float]) -> np.ndarray:
    """A record for this dataset, or a clean 409 for a stale request.

    Switching datasets while a request is in flight can send the old dataset's
    record under the new dataset's name; that is not a server error.
    """
    arr = np.asarray(values, float).ravel()
    if arr.size != len(e.names):
        raise HTTPException(409, f"record has {arr.size} values, {e.ds} needs {len(e.names)}")
    return arr


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/datasets")
def datasets() -> list[dict[str, Any]]:
    return [{"ds": k, "title": v["title"]} for k, v in DATASETS.items()]


@app.get("/api/meta/{ds}")
def meta(ds: str) -> dict[str, Any]:
    e = _eng(ds)
    out = e.meta()
    out["people"] = e.people()
    return out


@app.get("/api/person/{ds}/{record}")
def person(ds: str, record: int) -> dict[str, Any]:
    e = _eng(ds)
    if not 0 <= record < e.bundle.X_test.shape[0]:
        raise HTTPException(404, "no such record")
    x = e.row(record)
    return {"record": record, "x": [float(v) for v in x], "p": e.p(x)}


@app.get("/api/random/{ds}")
def random_rejected(ds: str) -> dict[str, Any]:
    e = _eng(ds)
    X = e.bundle.X_test
    p = e.model.predict_proba(X)[:, 1]
    pool = np.flatnonzero(p < e.meta()["threshold"])
    r = int(np.random.default_rng().choice(pool))
    return person(ds, r)


@app.post("/api/score")
def score(body: ScoreIn) -> dict[str, Any]:
    e = _eng(body.ds)
    return e.score(_vec(e, body.base), _vec(e, body.edit))


@app.post("/api/probe")
def probe(body: ScoreIn) -> dict[str, Any]:
    """Plain model score of a record (used while describing a new person)."""
    e = _eng(body.ds)
    x = e.clip(_vec(e, body.edit))
    return {"p": e.p(x), "x": [float(v) for v in x]}


@app.post("/api/advise")
def advise(body: AdviseIn) -> dict[str, Any]:
    e = _eng(body.ds)
    return e.advise(_vec(e, body.base), body.method, body.record)


@app.get("/api/truth")
def hidden_truth() -> dict[str, Any]:
    """Twin-world results: every plan judged by a hidden true causal model."""
    return truth()


@app.get("/api/crowd/{ds}")
def crowd(ds: str) -> dict[str, Any]:
    return _eng(ds).crowd()


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _warm() -> None:
    for ds in DATASETS:
        try:
            engine(ds).ensemble("audit")   # certificates need it; built once, then cached
            engine(ds).crowd()
        except Exception as exc:  # noqa: BLE001
            logging.warning("warm-up %s failed: %s", ds, exc)


def main() -> None:
    port = int(os.environ.get("DEMO_PORT", "8600"))
    engine("heloc")  # first screen ready before the browser opens
    threading.Thread(target=_warm, daemon=True).start()
    if not os.environ.get("DEMO_NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
