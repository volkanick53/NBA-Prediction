"""HTML pages (server-rendered with Jinja2)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from api.services import live, preds

router = APIRouter()
CONF_LEVELS = [50, 55, 58, 60]
templates = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "templates")
# cache-busting version for the stylesheet (changes whenever style.css changes)
templates.env.globals["css_v"] = int((Path(__file__).resolve().parents[1] / "static" / "style.css").stat().st_mtime)



def us_today() -> str:
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")


def _date(d: str | None) -> str:
    d = d or us_today()
    try:
        datetime.strptime(d, "%Y%m%d")
    except ValueError:
        raise HTTPException(400, "date must be YYYYMMDD")
    return d


def _nav(d: str, request: Request | None = None) -> dict:
    dt = datetime.strptime(d, "%Y%m%d")
    keep = {k: v for k, v in (request.query_params.items() if request else []) if k not in ("date", "game")}

    def url(day: str) -> str:
        return str(request.url.path if request else "/") + "?" + urlencode({**keep, "date": day})

    prev, nxt, today = ((dt - timedelta(days=1)).strftime("%Y%m%d"),
                        (dt + timedelta(days=1)).strftime("%Y%m%d"), us_today())
    return {"date": d, "label": dt.strftime("%a, %b ") + str(dt.day) + dt.strftime(", %Y"), "today": today,
            "prev_url": url(prev), "next_url": url(nxt), "today_url": url(today)}


def _render(request: Request, name: str, **ctx) -> HTMLResponse:
    if "nav" in ctx:
        ctx["nav"] = _nav(ctx["nav"]["date"], request)
    return templates.TemplateResponse(request, name, ctx)


@router.get("/", response_class=HTMLResponse)
def fixtures(request: Request, date: str | None = None):
    d = _date(date)
    return _render(request, "fixtures.html", page="fixtures", nav={"date": d},
                   games=live.scoreboard(d), preds=preds.games(d))


@router.get("/game/{game_id}", response_class=HTMLResponse)
def game_page(request: Request, game_id: str, date: str | None = None, tab: str = "box"):
    d = _date(date)
    g = live.game(game_id)
    p = preds.games(d).get(game_id)
    rows = preds.props(d, game_id)
    actual = live.actual_stats(game_id) if g["state"] != "pre" else {}
    breakouts = json.loads(p["breakout_candidates"]) if p and p.get("breakout_candidates") else []
    return _render(request, "game.html", page="fixtures", nav={"date": d}, g=g, p=p, rows=rows,
                   actual=actual, tab=tab if tab in ("box", "predictions") else "box",
                   breakouts=breakouts, label=preds.label(p["home_win_prob"]) if p else None)


@router.get("/predictions", response_class=HTMLResponse)
def predictions(request: Request, date: str | None = None):
    d = _date(date)
    board = {g["id"]: g for g in live.scoreboard(d)}
    items = [{"b": board[gid], "p": p, "label": preds.label(p["home_win_prob"])}
             for gid, p in preds.games(d).items() if gid in board]
    items.sort(key=lambda x: x["b"]["start_iso"])
    return _render(request, "predictions.html", page="predictions", nav={"date": d}, items=items)


@router.get("/confidence", response_class=HTMLResponse)
def confidence(request: Request, date: str | None = None, stat: str = "pts",
               conf: int = 55, game: str | None = Query(None)):
    d = _date(date)
    stat = stat if stat in preds.STATS else "pts"
    conf = conf if conf in CONF_LEVELS else 55
    rows = preds.confidence_table(d, stat, conf / 100, game or None)
    return _render(request, "confidence.html", page="confidence", nav={"date": d}, rows=rows,
                   stat=stat, stats=preds.STATS, conf=conf, levels=CONF_LEVELS,
                   games=live.scoreboard(d), game_id=game or "")


@router.get("/accuracy", response_class=HTMLResponse)
def accuracy(request: Request, date: str | None = None):
    d = _date(date)
    return _render(request, "accuracy.html", page="accuracy", nav={"date": d},
                   acc=preds.night_accuracy(d), stats=preds.STATS)
