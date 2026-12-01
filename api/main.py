"""
api/main.py
===========
Website + JSON API (one FastAPI service).

    uvicorn api.main:app --reload --port 8000
    http://localhost:8000            scores
    http://localhost:8000/docs       JSON API (Swagger)
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routers import data, pages

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


def _warm_up() -> None:
    """Load today's and yesterday's data in the background so the first visitor doesn't wait."""
    from api.services import live, preds
    today = datetime.strptime(pages.us_today(), "%Y%m%d")
    dates = [today.strftime("%Y%m%d"), (today - timedelta(days=1)).strftime("%Y%m%d")]
    preds.warm(dates)
    for d in dates:
        try:
            live.prefetch([g["id"] for g in live.scoreboard(d)])
        except Exception as exc:
            logging.getLogger("warmup").warning("ESPN warm-up failed: %s", exc)
    preds._model()                                  # load the prop distributions once


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="NBA Predictions", description="Live NBA fixtures, box scores and model predictions.",
              version="1.0.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
app.include_router(pages.router)
app.include_router(data.router, prefix="/api", tags=["data"])


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(Path(__file__).parent / "static" / "favicon.svg", media_type="image/svg+xml")


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}
