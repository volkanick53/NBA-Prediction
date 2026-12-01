"""
api/services/live.py
====================
Live NBA data for the website straight from the public ESPN Site API:
fixtures with scores / status, and full box scores.

In-memory cache keyed by request: anything with a game still to finish refreshes
every 30 s, fully finished data is kept for 6 h. One pooled HTTP client (keep-alive)
and parallel fetching keep the site fast and polite to ESPN.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import httpx

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
LIVE_TTL, FINAL_TTL = 30, 6 * 3600
_http = httpx.Client(headers={"User-Agent": "nba-analytics-site/1.0"}, timeout=15,
                     limits=httpx.Limits(max_keepalive_connections=10))
_cache: dict[str, tuple[float, object]] = {}          # key -> (expires_at, data)


def _get(path: str, params: dict, finished) -> dict:
    """finished(data) -> True when nothing in the payload can change any more."""
    key = path + repr(sorted(params.items()))
    hit = _cache.get(key)
    if hit and time.time() < hit[0]:
        return hit[1]
    r = _http.get(f"{BASE}/{path}", params=params)
    r.raise_for_status()
    data = r.json()
    _cache[key] = (time.time() + (FINAL_TTL if finished(data) else LIVE_TTL), data)
    return data


def _all_final(data: dict) -> bool:
    ev = data.get("events", [])
    return bool(ev) and all(e.get("status", {}).get("type", {}).get("state") == "post" for e in ev)


def _summary_final(data: dict) -> bool:
    comp = (data.get("header", {}).get("competitions") or [{}])[0]
    return comp.get("status", {}).get("type", {}).get("state") == "post"


def prefetch(event_ids: list[str]) -> None:
    """Fetch several box scores in parallel (fills the cache)."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(game, event_ids))


def utc_iso(iso_utc: str) -> str:
    """Normalised ISO-8601 UTC timestamp; the page converts it to the visitor's local time."""
    try:
        return datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return ""


def _lum(hex_color: str) -> float:
    try:
        r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (0, 2, 4))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    except (ValueError, TypeError):
        return 0.0


def team_color(t: dict) -> str:
    """Team's primary colour; its alternate when the primary is too dark/light to read on a card."""
    for c in (t.get("color"), t.get("alternateColor")):
        if c and 0.12 < _lum(c) < 0.85:
            return "#" + c
    return "#64748b"


def _team(c: dict) -> dict:
    t = c.get("team", {})
    rec = (c.get("records") or [{}])[0].get("summary", "")
    logo = t.get("logo") or (t.get("logos") or [{}])[0].get("href", "")   # summary uses 'logos'
    return {"id": t.get("id"), "abbr": t.get("abbreviation", ""), "name": t.get("displayName", ""),
            "short": t.get("shortDisplayName", t.get("name", "")), "logo": logo,
            "record": rec, "score": c.get("score"), "winner": c.get("winner", False),
            "color": team_color(t)}


def scoreboard(date_str: str) -> list[dict]:
    """Games of a US date (YYYYMMDD) with live status and scores."""
    data = _get("scoreboard", {"dates": date_str}, _all_final)
    games = []
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        cs = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        st = ev.get("status", {}).get("type", {})
        games.append({
            "id": ev.get("id"), "start_iso": utc_iso(ev.get("date", "")),
            "state": st.get("state", "pre"),                # pre | in | post
            "status": st.get("shortDetail", ""),
            "home": _team(cs.get("home", {})), "away": _team(cs.get("away", {})),
            "venue": (comp.get("venue") or {}).get("fullName", ""),
        })
    games.sort(key=lambda g: (g["state"] == "post", g["start_iso"]))
    return games


def game(event_id: str) -> dict:
    """Header + box score of one game."""
    s = _get("summary", {"event": event_id}, _summary_final)
    comp = (s.get("header", {}).get("competitions") or [{}])[0]
    cs = {c.get("homeAway"): c for c in comp.get("competitors", [])}
    st = comp.get("status", {}).get("type", {})

    teams = []
    for blk in s.get("boxscore", {}).get("players", []):
        stat = (blk.get("statistics") or [{}])[0]
        keys, labels = stat.get("keys", []), stat.get("labels", [])
        players = []
        for a in stat.get("athletes", []):
            ath = a.get("athlete", {})
            players.append({
                "espn_id": str(ath.get("id", "")), "name": ath.get("displayName", ""),
                "pos": (ath.get("position") or {}).get("abbreviation", ""),
                "starter": bool(a.get("starter")),
                "dnp": bool(a.get("didNotPlay")) or not a.get("stats"),
                "reason": a.get("reason", ""),
                "stats": dict(zip(labels, a.get("stats", []))),
                "raw": dict(zip(keys, a.get("stats", []))),
            })
        teams.append({"abbr": blk.get("team", {}).get("abbreviation", ""),
                      "name": blk.get("team", {}).get("displayName", ""),
                      "logo": blk.get("team", {}).get("logo", ""),
                      "labels": labels, "players": players})
    home, away = _team(cs.get("home", {})), _team(cs.get("away", {}))
    # order box score away first, home second (as on the scoreboard)
    teams.sort(key=lambda t: 0 if t["abbr"] == away["abbr"] else 1)
    return {"id": event_id, "state": st.get("state", "pre"), "status": st.get("shortDetail", ""),
            "start_iso": utc_iso(comp.get("date", "")), "home": home, "away": away, "box": teams}


def actual_stats(event_id: str) -> dict[str, dict]:
    """espn_id -> {minutes, pts, trb, ast, fg3, stl, blk} for players who played."""
    g = game(event_id)
    out = {}
    for t in g["box"]:
        for p in t["players"]:
            if p["dnp"]:
                continue
            r = p["raw"]
            def num(k):
                try:
                    return float(str(r.get(k, "0")).split("-")[0].replace("+", ""))
                except ValueError:
                    return 0.0
            out[p["espn_id"]] = {"minutes": num("minutes"), "pts": num("points"), "trb": num("rebounds"),
                                 "ast": num("assists"), "stl": num("steals"), "blk": num("blocks"),
                                 "fg3": num("threePointFieldGoalsMade-threePointFieldGoalsAttempted")}
    return out
