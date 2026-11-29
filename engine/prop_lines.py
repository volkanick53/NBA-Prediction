"""
engine/prop_lines.py
====================
Sportsbook player prop lines (DraftKings via the ESPN core API).

    lines(event_id) -> {espn_athlete_id: {"pts": {"line": 20.5, "over": -112, "under": -108}, ...}}

ESPN lists every over/under line as two consecutive entries without a side label;
the FIRST entry is the Over. Verified against the one-sided "Milestones" markets
(Over 5.5 == 6+): on 195 lines the first entry matched the milestone price 189
times; the 6 exceptions were near pick'em lines where both sides cost the same.

The model never uses these lines; they are only the reference the predictions are
compared against (and graded on).
"""

from __future__ import annotations

import logging

import httpx

log = logging.getLogger("prop_lines")

CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{e}/competitions/{e}/odds/100/propBets"
MARKETS = {"Total Points": "pts", "Total Rebounds": "trb", "Total Assists": "ast",
           "Total 3-Point Field Goals": "fg3"}
_http = httpx.Client(headers={"User-Agent": "nba-analytics/1.0"}, timeout=20)


def _athlete(item: dict) -> str:
    return item.get("athlete", {}).get("$ref", "").split("/athletes/")[-1].split("?")[0]


def _american(item: dict) -> float | None:
    try:
        return float(item["odds"]["american"]["value"])
    except (KeyError, TypeError, ValueError):
        return None


def lines(event_id: str) -> dict[str, dict[str, dict]]:
    items, page = [], 1
    while True:
        r = _http.get(CORE.format(e=event_id), params={"limit": 1000, "page": page})
        if r.status_code != 200:
            break
        j = r.json()
        items += j.get("items", [])
        if page >= j.get("pageCount", 1):
            break
        page += 1
    rows = [x for x in items if x.get("type", {}).get("name") in MARKETS]
    out: dict[str, dict[str, dict]] = {}
    i = 0
    while i < len(rows) - 1:
        over, under = rows[i], rows[i + 1]
        same = (_athlete(over) == _athlete(under) and over["type"]["name"] == under["type"]["name"]
                and over["current"]["target"]["value"] == under["current"]["target"]["value"])
        if not same:                       # unpaired entry: skip it and resync
            i += 1
            continue
        out.setdefault(_athlete(over), {})[MARKETS[over["type"]["name"]]] = {
            "line": float(over["current"]["target"]["value"]),
            "over": _american(over), "under": _american(under)}
        i += 2
    log.info("Prop lines %s: %d players", event_id, len(out))
    return out


def american_to_prob(a: float | None) -> float | None:
    if a is None:
        return None
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def no_vig(over: float | None, under: float | None) -> float | None:
    """Market probability of the Over with the bookmaker margin removed."""
    po, pu = american_to_prob(over), american_to_prob(under)
    if po is None or pu is None:
        return None
    return po / (po + pu)
