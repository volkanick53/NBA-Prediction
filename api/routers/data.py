"""JSON API - the same data the pages show."""

from __future__ import annotations

from fastapi import APIRouter, Query

from api.routers.pages import _date
from api.services import live, preds

router = APIRouter()


@router.get("/games")
def api_games(date: str | None = Query(None, description="US date YYYYMMDD")):
    d = _date(date)
    p = preds.games(d)
    return [{**g, "prediction": p.get(g["id"])} for g in live.scoreboard(d)]


@router.get("/games/{game_id}")
def api_game(game_id: str, date: str | None = None):
    d = _date(date)
    return {"game": live.game(game_id), "prediction": preds.games(d).get(game_id),
            "players": preds.props(d, game_id)}


@router.get("/confidence")
def api_confidence(date: str | None = None, stat: str = "pts", conf: float = 0.55,
                   game_id: str | None = None):
    return preds.confidence_table(_date(date), stat if stat in preds.STATS else "pts", conf, game_id)


@router.get("/accuracy")
def api_accuracy(date: str | None = None):
    return preds.night_accuracy(_date(date))
