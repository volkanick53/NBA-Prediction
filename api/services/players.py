"""
api/services/players.py
=======================
Player pages: profile and game log straight from ESPN (fresh after every game),
the model's predictions for the player from BigQuery, and a searchable index of
every player who has appeared this season.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import numpy as np

log = logging.getLogger("players")

WEB = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes"
_http = httpx.Client(headers={"User-Agent": "nba-analytics-site/1.0"}, timeout=15)
_cache: dict[str, tuple[float, object]] = {}
STAT_KEYS = ("pts", "reb", "ast", "fg3")
ET = ZoneInfo("America/New_York")


def _cached(key: str, ttl: float, fn):
    hit = _cache.get(key)
    if hit and time.time() < hit[0]:
        return hit[1]
    val = fn()
    _cache[key] = (time.time() + ttl, val)
    return val


def _num(v) -> float:
    try:
        return float(str(v).split("-")[0])
    except (TypeError, ValueError):
        return 0.0


def profile(espn_id: str) -> dict:
    def load():
        a = _http.get(f"{WEB}/{espn_id}").json().get("athlete", {})
        return {"id": espn_id, "name": a.get("displayName", ""), "team": (a.get("team") or {}).get("abbreviation", ""),
                "team_name": (a.get("team") or {}).get("displayName", ""),
                "position": (a.get("position") or {}).get("displayName", ""), "jersey": a.get("displayJersey", ""),
                "age": a.get("age"), "height": a.get("displayHeight", ""), "experience": (a.get("experience") or {}).get("years")}
    return _cached(f"profile:{espn_id}", 3600, load)


def gamelog(espn_id: str) -> list[dict]:
    """This season's regular-season games, most recent first."""
    def load():
        j = _http.get(f"{WEB}/{espn_id}/gamelog").json()
        names, events = j.get("names", []), j.get("events", {})
        rows = []
        for st in j.get("seasonTypes", []):
            if "Regular Season" not in st.get("displayName", ""):
                continue
            for cat in st.get("categories", []):
                for e in cat.get("events", []):
                    meta = events.get(e.get("eventId"), {})
                    opp = meta.get("opponent", {})
                    v = dict(zip(names, e.get("stats", [])))
                    gd = datetime.fromisoformat(meta.get("gameDate", "1970-01-01T00:00:00+00:00").replace("Z", "+00:00"))
                    us = gd.astimezone(ET)
                    rows.append({
                        "game_id": e.get("eventId"), "date": us.strftime("%Y-%m-%d"), "label": us.strftime("%b %d"),
                        "opp": opp.get("abbreviation", "") if isinstance(opp, dict) else str(opp),
                        "opp_logo": opp.get("logo", "") if isinstance(opp, dict) else "",
                        "at": meta.get("atVs", ""), "result": meta.get("gameResult", ""),
                        "score": meta.get("score", ""), "min": _num(v.get("minutes")), "pts": _num(v.get("points")),
                        "reb": _num(v.get("totalRebounds")), "ast": _num(v.get("assists")),
                        "fg3": _num(v.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted")),
                        "stl": _num(v.get("steals")), "blk": _num(v.get("blocks")), "tov": _num(v.get("turnovers")),
                        "fg": v.get("fieldGoalsMade-fieldGoalsAttempted", ""),
                        "three": v.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "")})
        rows.sort(key=lambda r: r["date"], reverse=True)
        return rows
    return _cached(f"log:{espn_id}", 1800, load)


def predictions(espn_id: str) -> dict[str, dict]:
    """game_id -> our prediction row for this player (BigQuery)."""
    def load():
        from google.cloud import bigquery
        from api.services.preds import _bq
        from engine.data import DATASET
        rows = _bq(f"""SELECT game_date, game_id, proj_minutes, proj_pts, proj_trb, proj_ast, proj_fg3,
                              pts_p10, pts_p90, line_pts, line_trb, line_ast, line_fg3
                       FROM `{DATASET}.pred_player_props` WHERE espn_id = @id""",
                   [bigquery.ScalarQueryParameter("id", "STRING", espn_id)])
        return {r["game_id"]: r for r in rows}
    try:
        return _cached(f"pred:{espn_id}", 1800, load)
    except Exception as exc:
        log.warning("predictions for %s unavailable: %s", espn_id, exc)
        return {}


def _avg(rows: list[dict]) -> dict:
    if not rows:
        return {}
    return {k: float(np.mean([r[k] for r in rows])) for k in ("min",) + STAT_KEYS}


def page(espn_id: str) -> dict:
    with ThreadPoolExecutor(max_workers=3) as pool:
        fp, fl, fr = pool.submit(profile, espn_id), pool.submit(gamelog, espn_id), pool.submit(predictions, espn_id)
        prof, log_rows, preds = fp.result(), fl.result(), fr.result()
    played = {r["game_id"] for r in log_rows}
    for r in log_rows:                     # attach our projection where the model predicted the game
        p = preds.get(r["game_id"])
        r["proj"] = None if not p else {"pts": p["proj_pts"], "reb": p["proj_trb"], "ast": p["proj_ast"],
                                          "fg3": p["proj_fg3"]}
    today = datetime.now(ET).strftime("%Y-%m-%d")
    upcoming = sorted((p for gid, p in preds.items() if gid not in played and str(p["game_date"]) >= today),
                      key=lambda p: str(p["game_date"]))
    return {"profile": prof, "log": log_rows, "season": _avg(log_rows), "last5": _avg(log_rows[:5]),
            "gp": len(log_rows), "next": upcoming[0] if upcoming else None}


def index() -> list[dict]:
    """Every player with a game this season (BigQuery), with season averages - for the search page."""
    def load():
        from api.services.preds import _bq
        from engine.data import DATASET
        return _bq(f"""
            SELECT espn_id, ARRAY_AGG(player_name ORDER BY game_date DESC LIMIT 1)[OFFSET(0)] AS name,
                   ARRAY_AGG(team ORDER BY game_date DESC LIMIT 1)[OFFSET(0)] AS team, COUNT(*) AS gp,
                   AVG(minutes) AS min, AVG(pts) AS pts, AVG(trb) AS reb, AVG(ast) AS ast, AVG(fg3m) AS fg3
            FROM `{DATASET}.espn_player_boxscores` GROUP BY espn_id
            ORDER BY pts DESC""", [])
    try:
        return _cached("index", 3600, load)
    except Exception as exc:
        log.warning("player index unavailable: %s", exc)
        return []
