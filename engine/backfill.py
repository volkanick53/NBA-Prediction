"""
engine/backfill.py
==================
Simulated predictions for the part of the season before the live pipeline started.

For every game day in [start, end) the model is run walk-forward exactly as in the
validation (models/train.py): player states, team ratings and the scoring-level
correction use ONLY games played before that day; the model itself was trained on
2022-25 and never saw this season. Output is stored in the same BigQuery tables as the
live predictions but with model_version = "v3-backfill" so it is never mixed with live
results.

Differences from a real pre-game prediction (stated on the site):
  * lineup = players who actually appeared (no historical injury reports exist)
  * Vegas game and player lines are the CLOSING lines, not the lines at prediction time

    python -m engine.backfill --start 20261020 --end 20261123
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from engine import data, market, prop_lines, prediction_store
from engine.features import FeatureParams, game_table, player_states, team_features_from_states
from engine.game_model import (PROP_FEATS, PROP_RATE_STATS, PROP_STATS, PROP_THRESHOLDS, GameModel,
                               game_dataset, total_level)
from engine.live_engine import MIN_PROP_MINUTES, ROLE_PTS, TEAM_FULL_NAMES, espn_abbr
from engine.team_ratings import RatingParams, walk_ratings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from train import prop_dataset  # noqa: E402

log = logging.getLogger("backfill")
VERSION = "v3-backfill"


def run(start: str, end: str, store: bool = True) -> None:
    d0, d1 = pd.Timestamp(datetime.strptime(start, "%Y%m%d")), pd.Timestamp(datetime.strptime(end, "%Y%m%d"))
    model = GameModel.load()
    meta = model.meta
    pg, G, id_map = data.player_games(d1.date(), push_bq=False)
    espn_of = {v: k for k, v in id_map.items()}                 # BBRef id -> ESPN id

    states = player_states(pg, meta["prior_rates"], FeatureParams(**meta["feature_params"]))
    games = game_table(pg)
    rfeat, _ = walk_ratings(games, RatingParams(**meta["rating_params"]))
    cur = states[states["season"] == data.CURRENT_SEASON]
    TF, m_all = team_features_from_states(cur)
    D = game_dataset(games[games["season"] == data.CURRENT_SEASON], rfeat, TF)
    D["m_model"] = model.margin.predict(D)
    D["t_model"] = model.total.predict(D) + total_level(D, model.total, meta["total_level_n0"])
    D = D.merge(G[["game_id", "market_spread", "market_total", "ml_home", "ml_away"]], on="game_id", how="left")
    D = D[(D["game_date"] >= d0) & (D["game_date"] < d1)]

    P = prop_dataset(cur, m_all, games, rfeat, TF)
    P = P[P["game_id"].isin(set(D["game_id"])) & (P["m"] >= MIN_PROP_MINUTES)].copy()
    for s in PROP_STATS:
        if meta["prop_method"].get(s) == "xgboost":
            P[f"pred_{s}"] = np.clip(model.prop_model(s).predict(P[PROP_FEATS]), 0, None)
        else:
            P[f"pred_{s}"] = P[f"x_{s}"]
    P["rank"] = P.groupby(["game_id", "team"])["m"].rank(ascending=False, method="first")

    # closing Vegas player lines (reference only), fetched in parallel
    with ThreadPoolExecutor(max_workers=8) as pool:
        book = dict(zip(D["game_id"], pool.map(_safe_lines, D["game_id"])))
    log.info("Backfill %s..%s: %d games, %d player lines, prop lines for %d games",
             start, end, len(D), len(P), sum(1 for b in book.values() if b))

    for day, Dd in D.groupby("game_date"):
        out_games, out_props = [], []
        for g in Dd.itertuples():
            mm = -g.market_spread if pd.notna(g.market_spread) else None
            mt = g.market_total if pd.notna(g.market_total) else None
            margin = market.blend(float(g.m_model), mm)
            total = market.blend(float(g.t_model), mt)
            hwp = float(norm.cdf(margin / model.sigma)) * 100
            props = _props(P[P["game_id"] == g.game_id], model, book.get(g.game_id) or {}, espn_of)
            role = [p for p in props if p["proj_pts"] < ROLE_PTS]
            breakouts = [{"player": p["player_name"], "team": p["team_id"], "proj_pts": p["proj_pts"],
                          "pts_p90": p.get("pts_p90"), "prob_20_plus": p["probabilities"].get("pts_20+")}
                         for p in sorted(role, key=lambda p: -p["probabilities"].get("pts_20+", 0))[:3]]
            mh = market.no_vig_home_prob(g.ml_home if pd.notna(g.ml_home) else None,
                                         g.ml_away if pd.notna(g.ml_away) else None)
            out_games.append({
                "game_id": g.game_id, "home_team": espn_abbr(g.home), "away_team": espn_abbr(g.away),
                "home_team_full": TEAM_FULL_NAMES.get(g.home, g.home), "match_time_tr": None,
                "proj_home_score": round(total / 2 + margin / 2, 1), "proj_away_score": round(total / 2 - margin / 2, 1),
                "proj_spread": round(margin, 1), "proj_total": round(total, 1),
                "spread_sd": round(model.sigma, 1), "total_sd": round(model.total_sigma, 1),
                "pred_game_pace": round(float(g.r_pace), 1), "home_win_prob": round(hwp, 1),
                "predicted_winner": espn_abbr(g.home if hwp >= 50 else g.away),
                "home_rest_days": int(g.home_rest), "away_rest_days": int(g.away_rest),
                "home_net_rating": round(float(g.r_home_off + g.r_home_def), 2),
                "away_net_rating": round(float(g.r_away_off + g.r_away_def), 2),
                "injury_report": {}, "breakout_candidates": breakouts,
                "model_spread": round(float(g.m_model), 1), "model_total": round(float(g.t_model), 1),
                "model_home_win_prob": round(float(norm.cdf(g.m_model / model.sigma)) * 100, 1),
                "market_spread": None if mm is None else float(g.market_spread), "market_total": mt,
                "market_ml_home": g.ml_home if pd.notna(g.ml_home) else None,
                "market_ml_away": g.ml_away if pd.notna(g.ml_away) else None,
                "market_home_win_prob": None if mh is None else round(100 * mh, 1),
                "market_weight": market.MARKET_WEIGHT if mm is not None else 0.0,
            })
            out_props.extend(props)
        output = {"date": day.strftime("%Y%m%d"), "generated_at": datetime.now(timezone.utc).isoformat(),
                  "games": out_games, "player_props": out_props}
        log.info("  %s: %d games, %d player lines", output["date"], len(out_games), len(out_props))
        if store:
            prediction_store.save_predictions(output, VERSION)


def _safe_lines(game_id: str) -> dict:
    try:
        return prop_lines.lines(game_id)
    except Exception as exc:
        log.warning("no prop lines for %s (%s)", game_id, exc)
        return {}


def _props(rows: pd.DataFrame, model: GameModel, book: dict, espn_of: dict) -> list[dict]:
    out = []
    for r in rows.itertuples():
        pid = r.player_id
        eid = pid[5:] if str(pid).startswith("espn_") else espn_of.get(pid)
        row = {"game_id": r.game_id, "player_id": pid, "espn_id": eid, "player_name": r.player_name,
               "team_id": espn_abbr(r.team), "position": "", "role": "starter" if r.rank <= 5 else "bench",
               "projected_mins": round(float(r.m), 1), "injury_status": None}
        probs = {}
        for s in PROP_STATS:
            key = "fg3" if s == "fg3m" else s
            v = float(getattr(r, f"pred_{s}"))
            row[f"proj_{key}"] = round(v, 1)
            dist = model.prop_dist.get(s)
            p10, p90 = float(dist.quantile(v, 0.1)[0]), float(dist.quantile(v, 0.9)[0])
            row[f"{key}_p10"], row[f"{key}_p90"] = round(p10, 1), round(p90, 1)
            row[f"sd_{key}"] = round((p90 - p10) / 2.563, 2)
            for k in PROP_THRESHOLDS[s]:
                probs[f"{key}_{k}+"] = round(float(dist.prob_at_least(v, k)[0]), 3)
        row["probabilities"] = probs
        for key, bl in (book.get(str(eid), {}) if eid else {}).items():
            dist = model.prop_dist.get("fg3m" if key == "fg3" else key)
            row[f"line_{key}"] = bl["line"]
            row[f"over_odds_{key}"], row[f"under_odds_{key}"] = bl["over"], bl["under"]
            row[f"p_over_{key}"] = round(float(dist.prob_at_least(row[f"proj_{key}"], bl["line"] + 0.5)[0]), 3)
        out.append(row)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description="Simulated (walk-forward) predictions for past dates")
    ap.add_argument("--start", default="20261020")
    ap.add_argument("--end", default="20261123", help="exclusive: first date with live predictions")
    ap.add_argument("--dry-run", action="store_true", help="compute but do not write to BigQuery")
    a = ap.parse_args()
    run(a.start, a.end, store=not a.dry_run)
