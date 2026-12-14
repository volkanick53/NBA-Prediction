"""Paper-betting simulation results (virtual money) for the private /lab page."""
from __future__ import annotations

import json
import time

from api.services.preds import _bq
from engine.data import DATASET

_cache: dict = {}
TTL = 300.0


def results() -> dict:
    hit = _cache.get("r")
    if hit and time.time() < hit[0]:
        return hit[1]
    daily = _bq(f"SELECT * FROM `{DATASET}.sim_daily` ORDER BY agent, date", [])
    arms = _bq(f"SELECT * FROM `{DATASET}.sim_arms` ORDER BY agent, belief DESC", [])
    slips = _bq(f"""SELECT * FROM `{DATASET}.sim_slips`
                    WHERE date >= (SELECT FORMAT_DATE('%Y-%m-%d', DATE_SUB(PARSE_DATE('%Y-%m-%d', MAX(date)), INTERVAL 6 DAY))
                                   FROM `{DATASET}.sim_slips`)
                    ORDER BY date DESC, agent, slip_id""", [])
    totals = _bq(f"""SELECT agent, style, COUNT(*) n, SUM(stake) staked, SUM(profit) profit,
                            COUNTIF(status = 'won') won
                     FROM `{DATASET}.sim_slips` WHERE status != 'pending'
                     GROUP BY agent, style ORDER BY agent, n DESC""", [])
    for s in slips:
        s["legs"] = json.loads(s["legs"])
    agents = {}
    for r in daily:
        a = agents.setdefault(r["agent"], {"days": []})
        a["days"].append(r)
    for name, a in agents.items():
        last = a["days"][-1]
        a["bankroll"] = last["bankroll"]
        a["open"] = last["open_stakes"]
        a["value"] = round(last["bankroll"] + last["open_stakes"], 2)
        a["low"] = min(d["bankroll"] for d in a["days"])
        a["styles_now"] = last["styles"]
        st = [t for t in totals if t["agent"] == name]
        staked = sum(t["staked"] for t in st)
        a["roi"] = sum(t["profit"] for t in st) / staked if staked else None
        a["by_style"] = st
        a["arms"] = [x for x in arms if x["agent"] == name]
        a["slips"] = [s for s in slips if s["agent"] == name]
    out = {"agents": agents, "dates": sorted({r["date"] for r in daily})}
    _cache["r"] = (time.time() + TTL, out)
    return out
