"""
api/services/preds.py
=====================
Our predictions for the website: read from BigQuery (pred_games / pred_player_props,
written by the daily Cloud Run job), with the local JSON output as fallback.

Also:
  * confidence vs. the real Vegas player lines;
    "k - 0.5" such that P(stat >= k) >= c, from the calibrated predictive
    distribution of the model (engine/game_model.PropDistribution);
  * accuracy of a night - predictions vs. real box scores once games are final.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from api.services import live

log = logging.getLogger("preds")

STATS = {  # site key -> (prediction column, distribution key, label)
    "pts": ("proj_pts", "pts", "Points"),
    "trb": ("proj_trb", "trb", "Rebounds"),
    "ast": ("proj_ast", "ast", "Assists"),
    "fg3": ("proj_fg3", "fg3m", "3-pointers"),
}
MIN_PROJ = {"pts": 8.0, "trb": 3.0, "ast": 2.0, "fg3": 1.0}   # ignore trivial predictions
# Predictions change about once a day, so they are cached for long and refreshed in the
# background (stale-while-revalidate): visitors never wait for BigQuery after the first load.
TODAY_TTL, PAST_TTL = 30 * 60, 6 * 3600
_cache: dict[str, tuple[float, object]] = {}          # date -> (expires_at, data)
_refreshing: set[str] = set()
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _model():
    from engine.game_model import GameModel
    return GameModel.load()


@lru_cache(maxsize=1)
def _client():
    from engine.data import bq_client
    return bq_client()


def _bq(sql: str, params: list) -> list[dict]:
    from google.cloud import bigquery
    job = _client().query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params))
    return [dict(r) for r in job.result()]


def _ttl(date_str: str) -> float:
    from zoneinfo import ZoneInfo
    today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")
    return PAST_TTL if date_str < today else TODAY_TTL


def _load(date_str: str) -> dict:
    """{'games': {game_id: row}, 'props': {game_id: [rows]}} for a US date (YYYYMMDD)."""
    hit = _cache.get(date_str)
    if hit:
        if time.time() >= hit[0]:
            _refresh_in_background(date_str)       # serve the stale copy, refresh behind it
        return hit[1]
    return _fetch(date_str)


def _refresh_in_background(date_str: str) -> None:
    with _lock:
        if date_str in _refreshing:
            return
        _refreshing.add(date_str)

    def work():
        try:
            _fetch(date_str)
        finally:
            with _lock:
                _refreshing.discard(date_str)
    threading.Thread(target=work, daemon=True).start()


def warm(dates: list[str]) -> None:
    """Pre-load dates (called at startup so the first visitor does not wait)."""
    for d in dates:
        try:
            _fetch(d)
        except Exception as exc:
            log.warning("warm-up of %s failed: %s", d, exc)


def _fetch(date_str: str) -> dict:
    iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
    out = {"games": {}, "props": {}}
    try:
        from google.cloud import bigquery
        from engine.data import DATASET
        p = [bigquery.ScalarQueryParameter("d", "DATE", iso)]
        with ThreadPoolExecutor(max_workers=2) as pool:      # both queries at once
            fg = pool.submit(_bq, f"SELECT * FROM `{DATASET}.pred_games` WHERE game_date = @d", p)
            fp = pool.submit(_bq, f"SELECT * FROM `{DATASET}.pred_player_props` WHERE game_date = @d", p)
            for r in fg.result():
                out["games"][r["game_id"]] = r
            for r in fp.result():
                out["props"].setdefault(r["game_id"], []).append(r)
    except Exception as exc:                       # offline / no credentials -> local JSON
        log.warning("BigQuery unavailable (%s); using local output", exc)
        f = Path("output") / f"predictions_{date_str}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            for g in d["games"]:
                out["games"][g["game_id"]] = {
                    "game_id": g["game_id"], "pred_home_score": g["proj_home_score"],
                    "pred_away_score": g["proj_away_score"], "pred_spread": g["proj_spread"],
                    "pred_total": g["proj_total"], "home_win_prob": g["home_win_prob"] / 100,
                    "model_spread": g.get("model_spread"), "market_spread": g.get("market_spread"),
                    "injuries_out": "; ".join(f"{t}: {r['player']}" for t, rep in g["injury_report"].items()
                                              for r in rep if r["excluded"]),
                    "breakout_candidates": json.dumps(g.get("breakout_candidates", []))}
            for p_ in d["player_props"]:
                out["props"].setdefault(p_["game_id"], []).append(
                    {**p_, "team": p_["team_id"], "proj_minutes": p_["projected_mins"]})
    _cache[date_str] = (time.time() + _ttl(date_str), out)
    return out


def games(date_str: str) -> dict[str, dict]:
    return _load(date_str)["games"]


def props(date_str: str, game_id: str | None = None) -> list[dict]:
    p = _load(date_str)["props"]
    rows = p.get(game_id, []) if game_id else [r for v in p.values() for r in v]
    return sorted(rows, key=lambda r: -(r.get("proj_minutes") or 0))


SIMULATED = "v3-backfill"


def is_simulated(date_str: str) -> bool:
    """True when the date's predictions were back-filled after the fact (engine/backfill.py)."""
    return any(g.get("model_version") == SIMULATED for g in games(date_str).values())


def label(home_win_prob: float) -> str:
    """Human label for a game probability."""
    fav = max(home_win_prob, 1 - home_win_prob)
    if fav < 0.60:
        return "Toss-up"
    if fav < 0.75:
        return "Slight favorite"
    return "Clear favorite"


# ---------------------------------------------------------------
# Confidence vs. the real Vegas player lines
# ---------------------------------------------------------------
_lines_cache: dict[str, tuple[float, dict]] = {}


def _vegas_lines(game_id: str) -> dict:
    """Vegas (DraftKings) player lines from ESPN; used when none were stored at prediction time."""
    hit = _lines_cache.get(game_id)
    if hit and time.time() < hit[0]:
        return hit[1]
    try:
        from engine.prop_lines import lines
        data = lines(game_id)
    except Exception as exc:
        log.warning("Vegas lines unavailable for %s (%s)", game_id, exc)
        data = {}
    _lines_cache[game_id] = (time.time() + 600, data)
    return data


# Raw model probabilities against real sportsbook lines are over-confident (model 74%
# -> 58% actual). Calibrated on 1,849 graded player lines (Nov 23-28, leave-one-night-out):
#     P = market + K * (model - market)
# matches observed hit rates in every bucket; raw model log-loss 0.701 vs 0.687 calibrated.
# Re-fit K as more prediction-time lines are stored (pred_player_props.line_*).
K_LINE = 0.22


def confidence_table(date_str: str, stat: str, min_conf: float, game_id: str | None = None) -> list[dict]:
    """
    For every player with a Vegas line: the side (over/under) the model leans to and its
    calibrated probability, next to Vegas' own (margin-free) probability for that side.
    Lines stored at prediction time are used when present, otherwise the current ESPN line.
    """
    from engine.prop_lines import no_vig
    col, dist_key, _ = STATS[stat]
    dist = _model().prop_dist.get(dist_key)
    final = _actuals(date_str)
    rows = []
    all_props = props(date_str, game_id)
    # games whose lines were stored at prediction time: a player without a stored line simply
    # had no Vegas line - don't refetch from ESPN for him (slow and pointless)
    stored_games = {r["game_id"] for r in all_props
                    if any(r.get(f"line_{s}") is not None for s in STATS)}
    for r in all_props:
        proj = r.get(col)
        if proj is None or dist is None:
            continue
        line, over, under = r.get(f"line_{stat}"), r.get(f"over_odds_{stat}"), r.get(f"under_odds_{stat}")
        if line is None and r["game_id"] in stored_games:
            continue
        if line is None:
            bl = _vegas_lines(r["game_id"]).get(str(r.get("espn_id")), {}).get(stat)
            if not bl:
                continue
            line, over, under = bl["line"], bl["over"], bl["under"]
        model_over = float(dist.prob_at_least(proj, line + 0.5)[0])
        mkt_over = no_vig(over, under)
        if mkt_over is None:
            continue
        p_over = mkt_over + K_LINE * (model_over - mkt_over)          # calibrated
        pick_over = p_over >= 0.5
        conf = p_over if pick_over else 1 - p_over
        if conf < min_conf:
            continue
        act = final.get(r["game_id"], {}).get(r.get("espn_id"))
        actual = act[stat] if act else None
        rows.append({
            "player": r["player_name"], "team": r["team"], "game_id": r["game_id"], "espn_id": r.get("espn_id"),
            "line": line, "pick": "Over" if pick_over else "Under", "conf": conf,
            "model": model_over if pick_over else 1 - model_over,
            "market": mkt_over if pick_over else 1 - mkt_over, "proj": proj,
            "actual": actual, "dnp": r["game_id"] in final and act is None,
            "hit": None if actual is None else ((actual > line) == pick_over)})
    return sorted(rows, key=lambda x: -x["conf"])


# ---------------------------------------------------------------
# Accuracy of a night
# ---------------------------------------------------------------
def _actuals(date_str: str) -> dict[str, dict]:
    """game_id -> espn_id -> actual stats, only for FINAL games."""
    out = {}
    try:
        final = [g["id"] for g in live.scoreboard(date_str) if g["state"] == "post"]
        live.prefetch(final)                       # box scores in parallel
        for gid in final:
            out[gid] = live.actual_stats(gid)
    except Exception as exc:
        log.warning("ESPN unavailable (%s)", exc)
    return out


def night_accuracy(date_str: str, top_n: int = 10) -> dict:
    final = _actuals(date_str)
    g_pred = games(date_str)
    board = {g["id"]: g for g in live.scoreboard(date_str)}
    # game level
    wins, spread_err, n_games = 0, [], 0
    for gid in final:
        p, b = g_pred.get(gid), board.get(gid)
        if not p or not b:
            continue
        hs, as_ = float(b["home"]["score"] or 0), float(b["away"]["score"] or 0)
        n_games += 1
        wins += int((p["home_win_prob"] >= 0.5) == (hs > as_))
        spread_err.append(abs(p["pred_spread"] - (hs - as_)))
    # player level
    best, mae = {}, {}
    for stat, (col, _, _) in STATS.items():
        errs = []
        for r in props(date_str):
            act = final.get(r["game_id"], {}).get(r.get("espn_id"))
            proj = r.get(col)
            if act is None or proj is None:
                continue
            e = act[stat] - proj
            errs.append(abs(e))
            if proj >= MIN_PROJ[stat]:
                best.setdefault(stat, []).append({"player": r["player_name"], "team": r["team"],
                                                  "espn_id": r.get("espn_id"),
                                                  "proj": proj, "actual": act[stat], "error": e,
                                                  "exact": abs(e) < 0.5})
        mae[stat] = float(np.mean(errs)) if errs else None
        best[stat] = sorted(best.get(stat, []), key=lambda x: abs(x["error"]))[:top_n]
    return {"games_final": n_games, "winners_correct": wins,
            "spread_mae": float(np.mean(spread_err)) if spread_err else None,
            "mae": mae, "best": best, "games_total": len(board)}


# ---------------------------------------------------------------
# Model performance - everything graded so far (live predictions)
# ---------------------------------------------------------------
_perf_cache: tuple[float, dict] | None = None
PERF_TTL = 30 * 60


def performance() -> dict:
    global _perf_cache
    if _perf_cache and time.time() < _perf_cache[0]:
        return _perf_cache[1]
    from engine.data import DATASET
    from engine.prop_lines import no_vig
    with ThreadPoolExecutor(max_workers=2) as pool:
        fg = pool.submit(_bq, f"""
            SELECT game_date, home_win_prob, winner_correct, spread_abs_error, total_abs_error,
                   log_loss, brier, model_spread_abs_error, market_spread_abs_error
            FROM `{DATASET}.v_game_prediction_results`
            WHERE actual_home_score IS NOT NULL AND model_version != '{SIMULATED}' ORDER BY game_date""", [])
        fp = pool.submit(_bq, f"""
            SELECT p.game_date, p.proj_pts, p.proj_trb, p.proj_ast, p.proj_fg3,
                   b.pts, b.trb, b.ast, b.fg3m AS fg3,
                   p.line_pts, p.over_odds_pts, p.under_odds_pts,
                   p.line_trb, p.over_odds_trb, p.under_odds_trb,
                   p.line_ast, p.over_odds_ast, p.under_odds_ast,
                   p.line_fg3, p.over_odds_fg3, p.under_odds_fg3
            FROM `{DATASET}.pred_player_props` p
            JOIN `{DATASET}.espn_player_boxscores` b ON b.game_id = p.game_id AND b.espn_id = p.espn_id
            WHERE p.model_version != '{SIMULATED}'""", [])
        G, P = fg.result(), fp.result()

    out: dict = {"games": None, "players": None, "calls": None}
    # ---- games ----
    if G:
        y = np.array([bool(g["winner_correct"]) for g in G])
        out["games"] = {
            "n": len(G), "acc": float(y.mean()),
            "spread_mae": float(np.mean([g["spread_abs_error"] for g in G])),
            "total_mae": float(np.mean([g["total_abs_error"] for g in G])),
            "log_loss": float(np.mean([g["log_loss"] for g in G])),
            "first": str(G[0]["game_date"]), "last": str(G[-1]["game_date"]),
        }
        vs = [g for g in G if g["model_spread_abs_error"] is not None and g["market_spread_abs_error"] is not None]
        if vs:
            out["games"]["vs_n"] = len(vs)
            out["games"]["model_vs_mae"] = float(np.mean([g["model_spread_abs_error"] for g in vs]))
            out["games"]["vegas_vs_mae"] = float(np.mean([g["market_spread_abs_error"] for g in vs]))
        # calibration: favourite's predicted probability vs how often it won
        pf = np.array([max(g["home_win_prob"], 1 - g["home_win_prob"]) for g in G])
        cal = []
        for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
            m = (pf >= lo) & (pf < hi)
            if m.sum():
                cal.append({"label": f"{round(lo*100)}–{min(round(hi*100), 100)}%", "n": int(m.sum()),
                            "predicted": float(pf[m].mean()), "actual": float(y[m].mean())})
        out["games"]["calibration"] = cal
        # running accuracy by date
        by, cum_c, cum_n, series = {}, 0, 0, []
        for g in G:
            by.setdefault(str(g["game_date"]), []).append(bool(g["winner_correct"]))
        for d, v in sorted(by.items()):
            cum_c += sum(v); cum_n += len(v)
            series.append({"date": d[5:], "night": sum(v) / len(v), "cumulative": cum_c / cum_n, "n": len(v)})
        out["games"]["series"] = series

    # ---- players: projection error + confidence calls against Vegas lines ----
    if P:
        mae = {}
        for stat in STATS:
            e = [abs(r[stat] - r[f"proj_{stat}"]) for r in P if r.get(f"proj_{stat}") is not None]
            mae[stat] = {"n": len(e), "mae": float(np.mean(e)) if e else None}
        out["players"] = {"n": len(P), "mae": mae}
        calls = []
        for stat, (_, dist_key, _) in STATS.items():
            dist = _model().prop_dist.get(dist_key)
            for r in P:
                line, proj = r.get(f"line_{stat}"), r.get(f"proj_{stat}")
                mkt = no_vig(r.get(f"over_odds_{stat}"), r.get(f"under_odds_{stat}"))
                if line is None or proj is None or mkt is None or dist is None:
                    continue
                p_over = mkt + K_LINE * (float(dist.prob_at_least(proj, line + 0.5)[0]) - mkt)
                over = p_over >= 0.5
                calls.append((max(p_over, 1 - p_over), (r[stat] > line) == over))
        if calls:
            c = np.array([x[0] for x in calls]); h = np.array([x[1] for x in calls])
            buckets = []
            for lo, hi in ((0.5, 0.55), (0.55, 0.58), (0.58, 0.6), (0.6, 1.0)):
                m = (c >= lo) & (c < hi)
                if m.sum():
                    buckets.append({"label": f"{round(lo*100)}–{round(hi*100)}%" if hi < 1 else f"{round(lo*100)}%+",
                                    "n": int(m.sum()), "predicted": float(c[m].mean()), "actual": float(h[m].mean())})
            strong = c >= 0.55
            out["calls"] = {"n": len(calls), "acc": float(h.mean()), "buckets": buckets,
                            "strong_n": int(strong.sum()),
                            "strong_acc": float(h[strong].mean()) if strong.any() else None}
    _perf_cache = (time.time() + PERF_TTL, out)
    return out


def backtest_summary() -> dict:
    """Walk-forward test results stored with the trained model (models/game_model.json)."""
    m = _model().meta
    t = m.get("test_metrics", {})
    p = m.get("prop_test_metrics", {})
    return {"games": t, "props": p, "trained_at": m.get("trained_at", "")[:10],
            "train_seasons": m.get("train_seasons", [])}
