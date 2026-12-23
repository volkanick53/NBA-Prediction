"""
engine/sim.py
=============
Paper-betting simulation: a few rule-based agents, each starting with $1,000 of VIRTUAL money,
bet on the model's predictions at the Vegas odds stored with them, and learn which betting
styles pay off. No real money and no sportsbook is involved.

Inputs (BigQuery, read-only):  pred_games / pred_player_props (predictions + odds stored before
tip-off) and espn_game_results / espn_player_boxscores (final results).
Outputs (BigQuery, rewritten on every run): sim_daily, sim_slips, sim_arms.

Design
------
* Every candidate bet ("leg") gets a calibrated probability:
      p = market + k * (model - market)
  market = no-vig probability from the two prices; k = 0.22 for player lines (the factor used on
  the Confidence page), 0.5 for game lines (the game model is better calibrated, and its
  published numbers already contain 25% market).
* A betting STYLE ("arm") turns tonight's legs into slips. The agents differ in the coupons they
  play, not in how much they stake:
    Careful  2-3 legs at total odds 5-6, 4-5 legs at 15-20, 3/5 and 4/6 systems; $5-20 a slip
    Bold     2 legs at total odds 5-6, 4-5 legs at 60-70; $10-20 a slip, never below $10
    Random   the control: singles, parlays, systems and builders with coin-flip legs
  Every leg of a parlay or system is from a different game. Among all combinations whose total
  odds fall in the style's range, the one with the highest expected return is played.
* Stakes (Careful, Bold) shrink as the odds grow and scale with the bankroll; see stake_for().
* Learning = a multi-armed bandit with Thompson sampling. For every arm the agent keeps the
  return on stake of each night it played it. Each night it draws a plausible ROI for every arm
  from its posterior (Normal, sceptical prior: slightly negative mean) and plays the arms with
  the best draws. The prior knows that long odds are noisy: a 65.0 coupon loses ~98% of the time
  even when fairly priced, so a losing streak on it says far less than one at 5.5.
  Only results settled BEFORE a night are used for that night.
* The whole season is replayed on every run (deterministic seeds), so there is no state to keep
  and a re-run gives identical results.

Pricing assumptions (stated on the results page):
  player lines and moneylines use the stored prices; spreads and totals are priced at -110
  (1.909), as their prices are not stored. Parlays multiply the leg prices. Same-game builders
  are cut by BUILDER_CUT per extra leg, as sportsbooks shorten correlated same-game parlays.
  A void leg (player did not play) or a push counts as price 1.0; a fully void slip is refunded.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from engine import data

log = logging.getLogger("sim")

DATASET = "nba-analytics-503718.nba_analytics"
T_DAILY, T_SLIPS, T_ARMS = (f"{DATASET}.sim_daily", f"{DATASET}.sim_slips", f"{DATASET}.sim_arms")
START_BANKROLL = 1000.0
K_PROP, K_GAME = 0.22, 0.5
SPREAD_TOTAL_PRICE = 1.909           # -110
BUILDER_CUT = 0.92                   # price multiplier per extra same-game leg
FLAT_RISK = 0.05                     # Random: share of the bankroll staked per night
LIVE_FROM = "2026-11-23"             # earlier dates: simulated predictions with closing lines
STATS = {"pts": "Points", "trb": "Rebounds", "ast": "Assists", "fg3": "3-pointers"}
SETTLED = ("win", "loss", "push", "void")
ACT = {"pts": "pts", "trb": "trb", "ast": "ast", "fg3": "fg3m"}


# ---------------------------------------------------------------
# Data -> legs
# ---------------------------------------------------------------
def american_to_decimal(a) -> float | None:
    if a is None or pd.isna(a) or a == 0:
        return None
    a = float(a)
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


def no_vig(dec_a: float | None, dec_b: float | None) -> float | None:
    if not dec_a or not dec_b:
        return None
    ia, ib = 1 / dec_a, 1 / dec_b
    return ia / (ia + ib)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    c = data.bq_client()
    stat_cols = ", ".join(f"p.line_{s}, p.over_odds_{s}, p.under_odds_{s}, p.p_over_{s}" for s in STATS)
    props = c.query(f"""
        SELECT p.game_date, p.game_id, p.player_name, p.team, p.espn_id, {stat_cols},
               r.game_id IS NOT NULL AS final, b.espn_id IS NOT NULL AS played,
               b.pts AS a_pts, b.trb AS a_trb, b.ast AS a_ast, b.fg3m AS a_fg3m
        FROM `{DATASET}.pred_player_props` p
        LEFT JOIN `{DATASET}.espn_game_results` r ON r.game_id = p.game_id
        LEFT JOIN `{DATASET}.espn_player_boxscores` b ON b.game_id = p.game_id AND b.espn_id = p.espn_id
    """).to_dataframe()
    games = c.query(f"""
        SELECT p.game_date, p.game_id, p.home_team, p.away_team, p.home_win_prob, p.pred_spread,
               p.pred_total, p.spread_sd, p.total_sd, p.market_spread, p.market_total,
               p.market_ml_home, p.market_ml_away, r.home_pts, r.away_pts
        FROM `{DATASET}.pred_games` p
        LEFT JOIN `{DATASET}.espn_game_results` r ON r.game_id = p.game_id
    """).to_dataframe()
    props = props.drop_duplicates(["game_id", "espn_id"])
    games = games.drop_duplicates("game_id")
    for df in (props, games):
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    return props, games


def _result(hit: bool | None, push: bool = False, void: bool = False) -> str | None:
    if void:
        return "void"
    if push:
        return "push"
    return None if hit is None else ("win" if hit else "loss")


def _alt(r: dict) -> dict:
    """The opposite side of a leg: its price/probability swapped, the result flipped."""
    flip = {"win": "loss", "loss": "win"}
    return {**r, "desc": r["opp_desc"], "opp_desc": r["desc"], "price": r["opp_price"], "opp_price": r["price"],
            "p": 1 - r["p"], "model_p": 1 - r["model_p"], "mkt_p": 1 - r["mkt_p"],
            "result": flip.get(r["result"], r["result"]), "alt": True}


def build_legs(props: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    matchup = {g.game_id: f"{g.away_team} @ {g.home_team}" for g in games.itertuples()}
    for r in props.itertuples():
        for s, label in STATS.items():
            line, p_over = getattr(r, f"line_{s}"), getattr(r, f"p_over_{s}")
            if pd.isna(line) or pd.isna(p_over):
                continue
            o_dec = american_to_decimal(getattr(r, f"over_odds_{s}"))
            u_dec = american_to_decimal(getattr(r, f"under_odds_{s}"))
            mkt = no_vig(o_dec, u_dec)
            if mkt is None:
                continue
            p = mkt + K_PROP * (float(p_over) - mkt)
            over = p >= 0.5
            act = getattr(r, f"a_{ACT[s]}")
            hit = None
            if r.final and r.played and not pd.isna(act):
                hit = (float(act) > line) == over
            rows.append({
                "date": r.game_date, "game_id": r.game_id, "matchup": matchup.get(r.game_id, ""),
                "market": s, "player": r.player_name,
                "desc": f"{r.player_name} {'over' if over else 'under'} {line:g} {label.lower()}",
                "price": o_dec if over else u_dec, "p": p if over else 1 - p,
                "model_p": float(p_over) if over else 1 - float(p_over), "mkt_p": mkt if over else 1 - mkt,
                "result": _result(hit, void=bool(r.final and not r.played)),
                "actual": None if pd.isna(act) else float(act),
                "opp_desc": f"{r.player_name} {'under' if over else 'over'} {line:g} {label.lower()}",
                "opp_price": u_dec if over else o_dec})
    for g in games.itertuples():
        final = not pd.isna(g.home_pts)
        margin = (g.home_pts - g.away_pts) if final else None
        total = (g.home_pts + g.away_pts) if final else None
        mu = matchup.get(g.game_id, "")
        # moneyline
        h_dec, a_dec = american_to_decimal(g.market_ml_home), american_to_decimal(g.market_ml_away)
        mkt = no_vig(h_dec, a_dec)
        if mkt is not None and not pd.isna(g.home_win_prob):
            model = float(g.home_win_prob)
            p = mkt + K_GAME * (model - mkt)
            home = p >= 0.5
            rows.append({"date": g.game_date, "game_id": g.game_id, "matchup": mu, "market": "ml",
                         "player": None, "desc": f"{g.home_team if home else g.away_team} to win",
                         "price": h_dec if home else a_dec, "p": p if home else 1 - p,
                         "model_p": model if home else 1 - model, "mkt_p": mkt if home else 1 - mkt,
                         "result": None if not final else ("win" if (margin > 0) == home else "loss"),
                         "actual": margin, "opp_desc": f"{g.away_team if home else g.home_team} to win",
                         "opp_price": a_dec if home else h_dec})
        # spread (market_spread = home handicap)
        if not pd.isna(g.market_spread) and not pd.isna(g.pred_spread):
            model = float(norm.cdf((g.pred_spread + g.market_spread) / g.spread_sd))
            p = 0.5 + K_GAME * (model - 0.5)
            home = p >= 0.5
            hs = g.market_spread
            res = None
            if final:
                cover = margin + hs
                res = "push" if cover == 0 else ("win" if (cover > 0) == home else "loss")
            team, h = (g.home_team, hs) if home else (g.away_team, -hs)
            rows.append({"date": g.game_date, "game_id": g.game_id, "matchup": mu, "market": "spread",
                         "player": None, "desc": f"{team} {h:+g}", "price": SPREAD_TOTAL_PRICE,
                         "p": p if home else 1 - p, "model_p": model if home else 1 - model, "mkt_p": 0.5,
                         "result": res, "actual": margin,
                         "opp_desc": f"{g.away_team if home else g.home_team} {(-h):+g}", "opp_price": SPREAD_TOTAL_PRICE})
        # total
        if not pd.isna(g.market_total) and not pd.isna(g.pred_total):
            model = float(norm.cdf((g.pred_total - g.market_total) / g.total_sd))
            p = 0.5 + K_GAME * (model - 0.5)
            over = p >= 0.5
            res = None
            if final:
                res = "push" if total == g.market_total else ("win" if (total > g.market_total) == over else "loss")
            rows.append({"date": g.game_date, "game_id": g.game_id, "matchup": mu, "market": "total",
                         "player": None, "desc": f"{mu} {'over' if over else 'under'} {g.market_total:g}",
                         "price": SPREAD_TOTAL_PRICE, "p": p if over else 1 - p,
                         "model_p": model if over else 1 - model, "mkt_p": 0.5, "result": res, "actual": total,
                         "opp_desc": f"{mu} {'under' if over else 'over'} {g.market_total:g}",
                         "opp_price": SPREAD_TOTAL_PRICE})
    rows += [_alt(r) for r in rows]                  # the other side of every line (used by Bold)
    L = pd.DataFrame(rows)
    L["alt"] = L["alt"].fillna(False).astype(bool)
    L = L[L["price"].notna() & (L["price"] > 1.01)].reset_index(drop=True)
    L["result"] = L["result"].where(L["result"].isin(SETTLED), None)
    L["edge"] = L["p"] * L["price"] - 1                      # expected return per unit, by our numbers
    L["disagree"] = (L["model_p"] - L["mkt_p"]).abs()        # how far the model is from Vegas
    L["leg_id"] = np.arange(len(L))
    return L


# ---------------------------------------------------------------
# Slips
# ---------------------------------------------------------------
@dataclass
class Slip:
    arm: str
    kind: str                     # single | parlay | system | builder
    legs: list[dict]
    combos: list[tuple] = field(default_factory=list)   # for systems: index tuples of the parlays
    stake: float = 0.0
    price_cut: float = 1.0

    def leg_price(self, leg: dict) -> float:
        return 1.0 if leg["result"] in ("void", "push") else leg["price"]

    @property
    def price(self) -> float:
        """Total price (for a system: average price of its parlays)."""
        if self.kind == "system":
            return float(np.mean([np.prod([self.legs[i]["price"] for i in c]) for c in self.combos]))
        return float(np.prod([lg["price"] for lg in self.legs]) * self.price_cut)

    def settle(self) -> tuple[str, float]:
        """(status, payout). payout includes the stake back when won/refunded."""
        res = [lg["result"] if lg["result"] in SETTLED else None for lg in self.legs]
        if self.kind == "system":
            if any(r is None for r in res):
                return "pending", 0.0
            unit = self.stake / len(self.combos)
            pay = 0.0
            for c in self.combos:
                legs = [self.legs[i] for i in c]
                if all(lg["result"] != "loss" for lg in legs):   # all settled here
                    pay += unit * float(np.prod([self.leg_price(lg) for lg in legs]))
            return ("won" if pay > self.stake else "lost" if pay == 0 else "partial"), pay
        if any(r == "loss" for r in res):
            return "lost", 0.0
        if any(r is None for r in res):
            return "pending", 0.0
        if all(r in ("void", "push") for r in res):
            return "refund", self.stake
        live = [lg for lg in self.legs if lg["result"] == "win"]  # voids/pushes count as 1.0
        cut = self.price_cut if len(live) == len(self.legs) else BUILDER_CUT ** max(len(live) - 1, 0)
        return "won", self.stake * float(np.prod([lg["price"] for lg in live])) * cut


def _top(L: pd.DataFrame, n: int, one_per_game: bool = False, key: str = "p") -> list[dict]:
    L = L.sort_values(key, ascending=False)
    if one_per_game:
        L = L.drop_duplicates("game_id")
    return L.head(n).to_dict("records")


def _builder(L: pd.DataFrame, rng, n_games: int, lo: int, hi: int, arm: str) -> list[Slip]:
    props = L[L["market"].isin(list(STATS)) & (L["p"] >= 0.55)]
    counts = props.groupby("game_id").size()
    gids = counts[counts >= lo].index.tolist()
    if not gids:
        return []
    best = props[props["game_id"].isin(gids)].groupby("game_id")["p"].mean().sort_values(ascending=False)
    slips = []
    for gid in best.index[:n_games]:
        g = props[props["game_id"] == gid].sort_values("p", ascending=False)
        g = g.groupby("player").head(2)                          # at most 2 lines per player
        n = int(rng.integers(lo, hi + 1))
        legs = g.head(n).to_dict("records")
        if len(legs) >= lo:
            slips.append(Slip(arm, "builder", legs, price_cut=BUILDER_CUT ** (len(legs) - 1)))
    return slips


@dataclass(frozen=True)
class Coupon:
    """Shape of a coupon style: legs, total-odds range and which legs are allowed."""
    label: str
    sizes: tuple[int, ...]             # number of legs, each from a different game
    odds: tuple[float, float]          # total odds (systems: odds of each parlay in it, on average)
    leg_odds: tuple[float, float]      # price range of a single leg
    both_sides: bool = False           # may also take the side the numbers call less likely
    system: int | None = None          # k of a k/n system


COUPONS = {
    "careful_5": Coupon("Parlay · 2-3 legs at 5-6", (2, 3), (5.0, 6.0), (1.4, 2.6)),
    "careful_15": Coupon("Parlay · 4-5 legs at 15-20", (4, 5), (15.0, 20.0), (1.4, 2.6)),
    "careful_sys35": Coupon("System 3/5 · 5 games", (5,), (4.5, 8.0), (1.5, 2.4), system=3),
    "careful_sys46": Coupon("System 4/6 · 6 games", (6,), (8.0, 14.0), (1.5, 2.4), system=4),
    "bold_2": Coupon("Parlay · 2 legs at 5-6", (2,), (5.0, 6.0), (1.7, 4.0), both_sides=True),
    "bold_4": Coupon("Parlay · 4 legs at 60-70", (4,), (60.0, 70.0), (1.8, 6.0), both_sides=True),
    "bold_5": Coupon("Parlay · 5 legs at 60-70", (5,), (60.0, 70.0), (1.8, 6.0), both_sides=True),
}
POOL = 24                              # legs considered per night when searching combinations


def _coupon_slip(arm: str, L: pd.DataFrame) -> list[Slip]:
    """The coupon with the highest expected return whose total odds are in the style's range."""
    c = COUPONS[arm]
    if not c.both_sides:
        L = L[~L["alt"]]
    L = L[L["price"].between(*c.leg_odds)].sort_values(["edge", "leg_id"], ascending=[False, True])
    n_games = L["game_id"].nunique()
    if n_games < min(c.sizes):
        return []
    # the best legs by expected return, the same number from every game so no game crowds out others
    L = L.groupby("game_id", sort=False).head(max(2, POOL // n_games)).head(max(POOL, 2 * n_games))
    price, p = L["price"].to_numpy(float), L["p"].to_numpy(float)
    game = pd.factorize(L["game_id"])[0]
    best = None
    for n in c.sizes:
        if n_games < n:
            continue
        idx = np.array(list(itertools.combinations(range(len(L)), n)))
        g = np.sort(game[idx], axis=1)
        idx = idx[(g[:, 1:] != g[:, :-1]).all(axis=1)]           # one leg per game
        if c.system:
            subs = list(itertools.combinations(range(n), c.system))
            odds = np.mean([price[idx[:, k]].prod(axis=1) for k in subs], axis=0)
            ev = np.mean([(price * p)[idx[:, k]].prod(axis=1) for k in subs], axis=0)
        else:
            odds, ev = price[idx].prod(axis=1), (price * p)[idx].prod(axis=1)
        ok = np.flatnonzero((odds >= c.odds[0]) & (odds <= c.odds[1]))
        if len(ok):
            j = ok[np.argmax(ev[ok])]
            if best is None or ev[j] > best[0]:
                best = (ev[j], idx[j])
    if best is None:
        return []
    legs = L.iloc[best[1]].to_dict("records")
    if c.system:
        return [Slip(arm, "system", legs, combos=list(itertools.combinations(range(len(legs)), c.system)))]
    return [Slip(arm, "parlay", legs)]


def make_slips(arm: str, L: pd.DataFrame, rng) -> list[Slip]:
    if arm in COUPONS:
        return _coupon_slip(arm, L)
    L = L[~L["alt"]]
    props = L[L["market"].isin(list(STATS))]
    games = L[~L["market"].isin(list(STATS))]
    if arm == "single_props_58":
        return [Slip(arm, "single", [x]) for x in _top(props[props["p"] >= 0.58], 5)]
    if arm == "single_props_55":
        return [Slip(arm, "single", [x]) for x in _top(props[props["p"] >= 0.55], 6)]
    if arm == "single_rebounds":
        return [Slip(arm, "single", [x]) for x in _top(props[(props["market"] == "trb") & (props["p"] >= 0.55)], 4)]
    if arm == "single_value":                        # highest expected return by our numbers
        return [Slip(arm, "single", [x]) for x in _top(L[L["edge"] > 0.02], 4, key="edge")]
    if arm == "single_games":
        return [Slip(arm, "single", [x]) for x in _top(games[games["p"] >= 0.55], 3)]
    if arm in ("parlay_2", "parlay_3", "parlay_4"):
        n = int(arm[-1])
        legs = _top(L[L["p"] >= 0.57], n, one_per_game=True)
        return [Slip(arm, "parlay", legs)] if len(legs) == n else []
    if arm == "parlay_favorites":
        legs = _top(games[games["market"] == "ml"], 3, one_per_game=True)
        return [Slip(arm, "parlay", legs)] if len(legs) == 3 else []
    if arm in ("system_2of3", "system_3of4"):
        n, k = (3, 2) if arm == "system_2of3" else (4, 3)
        legs = _top(L[L["p"] >= 0.52], n, one_per_game=True, key="disagree")
        if len(legs) < n:
            return []
        return [Slip(arm, "system", legs, combos=list(itertools.combinations(range(n), k)))]
    if arm == "builder_small":
        return _builder(L, rng, 1, 3, 4, arm)
    if arm == "builder_big":
        return _builder(L, rng, int(rng.integers(2, 4)), 6, 10, arm)
    raise ValueError(arm)


ARMS = ["single_props_58", "single_props_55", "single_rebounds", "single_value", "single_games",
        "parlay_2", "parlay_3", "parlay_4", "parlay_favorites", "system_2of3", "system_3of4",
        "builder_small", "builder_big"]
ARM_LABELS = {
    **{a: c.label for a, c in COUPONS.items()},
    "single_props_58": "Singles · player lines 58%+", "single_props_55": "Singles · player lines 55%+",
    "single_rebounds": "Singles · rebounds", "single_value": "Singles · best value",
    "single_games": "Singles · game lines", "parlay_2": "Parlay · 2 legs", "parlay_3": "Parlay · 3 legs",
    "parlay_4": "Parlay · 4 legs", "parlay_favorites": "Parlay · 3 favorites",
    "system_2of3": "System 2/3 · extreme calls", "system_3of4": "System 3/4 · extreme calls",
    "builder_small": "Bet builder · 3-4 legs", "builder_big": "Bet builder · 6-10 legs, 2-3 games",
}


# ---------------------------------------------------------------
# Agents
# ---------------------------------------------------------------
@dataclass
class AgentSpec:
    name: str
    label: str
    max_arms: int                # styles played per night
    stakes: list | None = None   # [(total odds below, $ per $1,000 of bankroll)]; None = flat 5% a night
    min_stake: float = 1.0
    prior_mean: float = -0.05    # sceptical: assume a style loses ~5% until shown otherwise
    belief_sd: float = 0.5       # how far a style's true return may plausibly be from prior_mean
    learns: bool = True
    arms: list = field(default_factory=lambda: list(ARMS))   # styles this agent may play


AGENTS = [
    AgentSpec("careful", "Careful", max_arms=2, min_stake=5,
              stakes=[(8, 20), (14, 10), (np.inf, 5)],
              arms=["careful_5", "careful_15", "careful_sys35", "careful_sys46"]),
    AgentSpec("bold", "Bold", max_arms=2, min_stake=10, stakes=[(14, 20), (np.inf, 10)],
              arms=["bold_2", "bold_4", "bold_5"]),
    AgentSpec("random", "Random (control)", max_arms=2, learns=False),
]


def stake_for(spec: AgentSpec, price: float, bank: float) -> float:
    """Whole-dollar stake: smaller at longer odds, in proportion to the bankroll, never below min_stake."""
    base = next(amount for below, amount in spec.stakes if price < below)
    return max(float(round(base * bank / START_BANKROLL)), spec.min_stake)


def posterior(obs: list[float], spec: AgentSpec, arm: str) -> tuple[float, float]:
    """
    Posterior mean and sd of an arm's ROI per night (Normal, known noise). One night at total odds
    O has ROI variance ~O, so the prior is worth O / belief_sd^2 nights: ~22 at 5.5, ~260 at 65.
    """
    var = float(np.mean(COUPONS[arm].odds)) if arm in COUPONS else 1.0
    n0 = var / spec.belief_sd ** 2
    mean = (n0 * spec.prior_mean + sum(obs)) / (n0 + len(obs))
    return float(mean), float(np.sqrt(var / (n0 + len(obs))))


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def _flip(leg: dict) -> dict:
    """The other side of a leg (used by the random control agent)."""
    if not leg.get("opp_price") or pd.isna(leg["opp_price"]):
        return leg
    flip = {"win": "loss", "loss": "win"}
    return {**leg, "desc": leg["opp_desc"], "price": leg["opp_price"], "p": 1 - leg["p"],
            "result": flip.get(leg["result"], leg["result"])}


def _slip_record(spec: AgentSpec, day: str, n: int, s: Slip) -> dict:
    status, pay = s.settle()
    return {"agent": spec.name, "date": day, "slip_id": f"{spec.name}-{day}-{n}", "arm": s.arm,
            "style": ARM_LABELS[s.arm], "kind": s.kind, "n_legs": len(s.legs),
            "system": f"{len(s.combos[0])}/{len(s.legs)}" if s.combos else None,
            "stake": round(s.stake, 2), "price": round(s.price, 2), "status": status,
            "payout": round(pay, 2), "profit": None if status == "pending" else round(pay - s.stake, 2),
            "legs": json.dumps([{"desc": lg["desc"], "matchup": lg["matchup"], "price": round(lg["price"], 2),
                                 "p": round(lg["p"], 3), "result": lg["result"],
                                 "actual": lg["actual"]} for lg in s.legs])}


def run_agent(spec: AgentSpec, L: pd.DataFrame):
    """Replay the season night by night. Returns (daily rows, slip rows, per-arm ROI history)."""
    bank = START_BANKROLL
    history: dict[str, list[float]] = {a: [] for a in spec.arms}       # ROI of each night an arm was played
    open_slips: list[tuple[str, Slip]] = []
    placed: list[tuple[str, int, Slip]] = []
    daily = []
    for d in sorted(L["date"].unique()):
        rng = np.random.default_rng(_seed(spec.name, d))
        # 1) settle what is final and learn from it (only information available before tonight)
        open_slips, returned = _settle(open_slips, history)
        bank += returned
        # 2) tonight's styles: Thompson sampling (or random for the control agent)
        Ld = L[L["date"] == d]
        if spec.learns:
            draws = {a: float(rng.normal(*posterior(history[a], spec, a))) for a in spec.arms}
        else:
            draws = {a: float(rng.random()) for a in spec.arms}
        ranked = sorted(spec.arms, key=lambda a: -draws[a])
        # 3) slips
        night, chosen = [], []
        for a in ranked:
            if len(chosen) == spec.max_arms:
                break
            slips_a = make_slips(a, Ld, rng)
            if spec.stakes and not slips_a:         # not enough games tonight: try the next style
                continue
            chosen.append(a)
            for s in slips_a:
                if not spec.learns:                     # control: same shape, random legs and sides
                    Lm = Ld[~Ld["alt"]]
                    pool = Lm if s.kind != "builder" else Lm[Lm["game_id"] == s.legs[0]["game_id"]]
                    if len(pool) >= len(s.legs):
                        legs = pool.sample(len(s.legs), random_state=int(rng.integers(1 << 30))).to_dict("records")
                        s.legs = [_flip(lg) if rng.random() < 0.5 else lg for lg in legs]   # coin-flip side
                        s.price_cut = BUILDER_CUT ** (len(s.legs) - 1) if s.kind == "builder" else 1.0
                night.append(s)
        staked = 0.0
        if night and bank >= 5:
            for s in night:
                per = (stake_for(spec, s.price, bank) if spec.stakes
                       else max(round(bank * FLAT_RISK / len(night), 2), spec.min_stake))
                if bank - staked < per:
                    break
                s.stake = per
                staked += per
                open_slips.append((d, s))
                placed.append((d, len(placed), s))
        bank -= staked
        daily.append({"agent": spec.name, "date": d, "styles": ", ".join(ARM_LABELS[a] for a in chosen),
                      "n_slips": sum(1 for x in placed if x[0] == d), "staked": round(staked, 2),
                      "returned": round(returned, 2), "bankroll": round(bank, 2),
                      "open_stakes": round(sum(s.stake for _, s in open_slips), 2),
                      "simulated": d < LIVE_FROM})
    # games of the last night that are already final: settle them now (as of today)
    open_slips, returned = _settle(open_slips, history)
    if daily:
        bank += returned
        daily[-1].update({"returned": round(daily[-1]["returned"] + returned, 2), "bankroll": round(bank, 2),
                          "open_stakes": round(sum(s.stake for _, s in open_slips), 2)})
    slips = [_slip_record(spec, day, n, s) for day, n, s in placed]
    return daily, slips, history


def _settle(open_slips: list, history: dict) -> tuple[list, float]:
    """Settle final slips; add each style's return per night to `history`. -> (still open, money back)."""
    returned, still_open, nights = 0.0, [], {}
    for day, s in open_slips:
        status, pay = s.settle()
        if status == "pending":
            still_open.append((day, s))
            continue
        returned += pay
        acc = nights.setdefault((day, s.arm), [0.0, 0.0])
        acc[0] += pay - s.stake
        acc[1] += s.stake
    for (_, arm), (profit, stake) in sorted(nights.items()):
        history[arm].append(profit / stake)
    return still_open, returned


def simulate() -> dict[str, pd.DataFrame]:
    props, games = load()
    L = build_legs(props, games)
    log.info("Legs: %d over %d nights", len(L), L["date"].nunique())
    out_daily, out_slips, out_arms = [], [], []
    for spec in AGENTS:
        daily, slips, hist = run_agent(spec, L)
        out_daily += daily
        out_slips += slips
        for a in spec.arms:
            obs = hist[a]
            m, _ = posterior(obs, spec, a)
            out_arms.append({"agent": spec.name, "arm": a, "style": ARM_LABELS[a], "nights": len(obs),
                             "avg_roi": round(float(np.mean(obs)), 4) if obs else None,
                             "belief": round(m, 4) if spec.learns else None})
    return {"daily": pd.DataFrame(out_daily), "slips": pd.DataFrame(out_slips), "arms": pd.DataFrame(out_arms)}


def store(res: dict[str, pd.DataFrame]) -> None:
    from google.cloud import bigquery
    c = data.bq_client()
    cfg = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    for key, table in (("daily", T_DAILY), ("slips", T_SLIPS), ("arms", T_ARMS)):
        c.load_table_from_dataframe(res[key], table, job_config=cfg).result()
    log.info("Stored simulation: %d days, %d slips", len(res["daily"]), len(res["slips"]))


def run(store_bq: bool = True) -> dict[str, pd.DataFrame]:
    res = simulate()
    if store_bq:
        store(res)
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="Paper-betting simulation (virtual money)")
    ap.add_argument("--no-store", action="store_true")
    a = ap.parse_args()
    r = run(not a.no_store)
    last = r["daily"].sort_values("date").groupby("agent").tail(1)
    print(last[["agent", "date", "bankroll", "open_stakes"]].to_string(index=False))
