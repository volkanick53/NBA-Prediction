# 🏀 NBA Game & Player Prediction Platform

**Live site: [nba-predictions.web.app](https://nba-predictions.web.app)**

An end-to-end data project: a self-built warehouse of five NBA seasons (scraped and modelled
in BigQuery), a nightly ingestion pipeline for the live season, a player-level forecasting
model validated strictly walk-forward on real outcomes, and a production system on Google
Cloud that publishes every prediction before tip-off and grades it after the final buzzer.

| | Result |
|---|---|
| Winner accuracy, unseen test season (2025-26, 1,230 games) | **69.7 %** (home-team baseline 55.4 %) |
| Log-loss / Brier, same season | **0.588 / 0.202** — win probabilities calibrated (predicted 0.86 → observed 0.85) |
| Mean absolute error, final margin / total | 11.1 / 14.9 points |
| Player points MAE (test season, players who played) | 4.46 (rate × minutes baseline 4.53), r = 0.74 |
| vs. Vegas closing line, 2026-27 (270 games, model out-of-sample) | margin MAE 11.00 vs 10.83; log-loss 0.582 vs 0.578 |

---

## 1. Data acquisition

### 1.1 Historical seasons — Basketball-Reference (`etl/`)

Five complete seasons (2021-22 → 2025-26) were collected by custom scrapers:

1. **URL discovery** (`get_urls.py`): every team's schedule page per season → ~6,600 unique
   box-score URLs.
2. **Box-score parsing** (`scrape_and_load.py`): Basketball-Reference hides most tables inside
   HTML comments; the parser unwraps `Comment` nodes, then reads both the *basic* and the
   *advanced* box score per team (`box-XXX-game-basic`, `box-XXX-game-advanced`) and joins them
   per player. One row per player-game, 44 columns (minutes, shooting splits, rebounds by type,
   assists, steals, blocks, turnovers, fouls, plus-minus, TS%, eFG%, USG%, ORB/DRB/AST/STL/BLK/TOV %,
   individual ORtg/DRtg, BPM).
3. **Absences** (`scrape_absences.py`): DNP / Did-Not-Dress / Not-With-Team lists per game.
4. **Season profiles** (`scrape_player_season_profiles.py`, `scrape_team_and_player_profiles.py`,
   `scrape_expanded_standings.py`): per-player advanced metrics (PER, WS, BPM, VORP), per-36 and
   per-100 rates, shot-location splits (0-3 ft … 3P, corner-3 share, assisted %), play-by-play
   positions and on/off; per-team pace, ratings, Four Factors and expanded standings.

Engineering details: polite crawling (3–4 s jittered delay, 30 s back-off on HTTP 429), resumable
runs (`find_missing_urls.py` diffs the URL list against what is already in BigQuery), loads via
`load_table_from_dataframe` (`WRITE_APPEND` for facts, `WRITE_TRUNCATE` for dimension snapshots).

### 1.2 Live season — ESPN APIs (`engine/espn_history.py`, `engine/prop_lines.py`)

| Endpoint | Used for |
|---|---|
| `scoreboard` | fixtures, status, final scores |
| `summary` | full box scores of finished games (cached forever — finished games are immutable) and the game's closing line |
| `teams/{id}/roster`, `injuries` | tonight's available players |
| core API `odds/…/propBets` | Vegas player lines (DraftKings) |

ESPN lists each over/under prop as two unlabeled consecutive entries. The side convention
(first = Over) was **verified empirically**, not assumed: on 195 lines the first entry's price
matched the one-sided *Milestones* market (Over 5.5 ≡ 6+) in 189 cases; the 6 exceptions were
pick'em lines.

### 1.3 Entity resolution

ESPN and Basketball-Reference use different player IDs. ESPN athletes are mapped to BBRef IDs by
normalised name (Unicode-folded, suffix-stripped, double-encoding repaired), with the player's
most recent team as tie-breaker. 484 current-season players are resolved; genuinely new players with
no BBRef history keep an `espn_<id>` key, so their history is just their ESPN games. Stored as
`dim_player_id_map`.

---

## 2. Warehouse (BigQuery, EU)

| Table | Grain | Rows | Design |
|---|---|---|---|
| `fact_player_boxscores` | player × game | 140,932 | partitioned by `game_date`, clustered by `team_id, player_id` |
| `fact_game_summaries` | game | 6,602 | partitioned by `game_date`, clustered by teams |
| `fact_player_absences` | player × game | 31,479 | partitioned by `game_date`, clustered by `team_id, status` |
| `dim_player_season_profiles` | player × season | 1,972 × 80 cols | advanced, per-36/100, shooting & pbp splits |
| `dim_team_season_profiles`, `dim_team_expanded_standings` | team × season | 150 / 90 | ratings, Four Factors, splits |
| `espn_player_boxscores`, `espn_game_results` | current season | refreshed nightly | same columns as the historical fact + closing lines |
| `dim_player_id_map` | ESPN id | 484 | entity resolution |
| **`v_player_games`** (view) | player × game | — | `UNION ALL` of historical + live with a common schema |
| `pred_games`, `pred_player_props` | game / player × game | — | partitioned by `game_date`; every published prediction |
| `v_game_prediction_results`, `v_player_prop_results` (views) | — | — | predictions joined to outcomes: errors, Brier, log-loss, model vs market |

Play-offs / play-in are excluded everywhere (BBRef labels them all "Regular Season"; they are
identified as a team's games beyond its 82nd).

---

## 3. Feature engineering (`engine/features.py`, `engine/team_ratings.py`)

Every feature is **point-in-time**: computed only from games strictly before the game being
predicted, the same code path in training, back-testing and production.

**Player state.** For each box-score stat *s* (14 stats incl. on-court plus-minus) a shrunk,
exponentially-decayed per-minute rate over the player's own games, across seasons:

$$\text{rate}_s=\frac{\sum_g d^{\,age_g}\,x_{s,g}+K\,\pi_s}{\sum_g d^{\,age_g}\,\text{min}_g+K},\qquad d=0.5^{1/h}$$

half-life *h* = 20 games and *K* = 250 prior minutes (both selected on the validation season);
π = the per-minute rates of players in their first 300 career minutes ("unknown player" prior).
Implemented with `scipy.signal.lfilter` per player — the full 146 k-row history is rebuilt in
seconds. Projected minutes = EWMA of minutes played (half-life 6 games).

**Lineup.** Available players = roster − injury report (Out/Doubtful). Expected minutes =
P(plays) × minutes-when-playing, then fitted to the 240-minute team total; any excess is taken
from players projected under 20 minutes first (rotation players keep their minutes, as coaches
do). Historical back-tests use the players who actually appeared; their projected minutes are
unbiased against actual minutes (−0.16 min for regulars).

**Projected team box score.** Σ minutes × rate over tonight's lineup — injuries and trades enter
the model automatically through who is in the sum.

**Opponent-adjusted team ratings.** Recency-weighted (half-life 60 days) ridge regression per
season:

$$\text{ORtg}_{A\,vs\,B}= \mu + o_A - d_B \pm h + \varepsilon,\qquad \text{Pace}=\mu_p + p_A + p_B + \varepsilon$$

with each team's parameters shrunk toward a prior worth 15 games (last season's final rating
regressed 50 % to the mean). Possessions follow Dean Oliver: FGA − ORB + TOV + 0.44·FTA.

**Context.** Rest days and back-to-backs from the schedule.

---

## 4. Models (`engine/game_model.py`, `models/train.py`)

**Game margin & total** — two ridge regressions on standardised features:
home-minus-away projected box score (12 stats) + rating margin + back-to-back difference for the
margin; summed box scores + rating total + pace for the total. Learned coefficients are
interpretable, e.g. per projected unit: steals +1.13 pts, defensive rebounds +0.34, on-court
plus-minus +0.57, rating margin +0.44, a back-to-back −2.4 pts. A walk-forward in-season level
correction (mean residual of earlier games, shrunk with 100 pseudo-games) tracks league-wide
scoring drift that player rates from prior seasons cannot see.

**Win probability.** P(home) = Φ(margin / σ), σ = 13.4 = residual SD on training seasons.

**Market blend.** Published margin/total = 0.75·model + 0.25·Vegas. On 2026-27 every metric
improves monotonically with the weight (margin MAE 11.00 → 10.93 → 10.83 for w = 0 / 0.25 / 1);
0.25 is a deliberate choice to keep the model's own view, which is stored separately
(`model_spread`, `model_total`).

**Player props.** One XGBoost regressor per stat on rate × projected minutes, usage shares,
opponent projected box score, ratings, pace, home and rest. A stat uses XGBoost only where it beat
plain rate × minutes on the validation season (points, rebounds, 3PM, blocks); otherwise the
baseline is kept (assists, steals).

**Predictive distributions.** Box-score stats are right-skewed and discrete, so a symmetric ±σ
under-prices breakout nights (normal approximation, lowest-probability bucket: predicted 0.1 % →
observed 0.9 % for 20+ points). Instead, the conditional distribution of the residual is learned
non-parametrically: training player-games are binned by prediction, each bin stores 101 residual
quantiles, new predictions interpolate between bins. Residuals come from **out-of-sample**
season-by-season cross-predictions (in-sample residuals would be too narrow). Test-season
calibration: P(points ≥ 20) predicted 16.0 % vs observed 15.7 %; 8.8 % of outcomes below the 10th
percentile, 90.2 % at or below the 90th.

**Confidence against Vegas player lines.** Raw model probabilities against real lines are
over-confident (raw 74 % → 58 % observed). On 1,849 graded lines, a one-parameter recalibration
toward the bookmaker's margin-free probability,

$$P = m + 0.22\,(p_{model} - m),$$

fitted leave-one-night-out, brings log-loss from 0.701 (raw) to 0.687 (market alone 0.686) and
matches observed hit rates in every bucket; calls at ≥ 58 % were right 61 % of the time.

---

## 5. Validation protocol

Strictly walk-forward; no information from a game's date or later is visible to its prediction.

| Phase | Seasons |
|---|---|
| burn-in (states and ratings warm up) | 2021-22 |
| hyper-parameter selection (half-life, prior strength, ridge α, level-correction strength) | train 2022-23 + 2023-24 → validate 2024-25 |
| final fit | 2022-23 … 2024-25 |
| **test — never used for any choice** | 2025-26 (full season) and 2026-27 to date |

**Ablation (2025-26 test):** full model log-loss 0.588 / margin MAE 11.14; ratings only 0.597 /
11.34; projected box score only 0.591 / 11.19 — both components carry independent signal.

**What the back-test assumes:** historical lineups are the players who actually appeared (no
pre-game injury reports exist for past seasons), so the back-test knows the final lineup; live
predictions rely on the injury report and are expected to be slightly worse.

The whole report is regenerated by `python models/train.py` → [`models/evaluation_report.txt`](models/evaluation_report.txt).

---

## 6. Production

```mermaid
flowchart LR
    BR[Basketball-Reference<br/>5 seasons] -->|etl/ scrapers| BQ[(BigQuery<br/>facts & dims)]
    ESPN[ESPN APIs<br/>scores · box scores · rosters<br/>injuries · lines] -->|nightly| CUR[(BigQuery<br/>live season)]
    BQ --> V[(v_player_games)]
    CUR --> V
    SCH[Cloud Scheduler<br/>every 15 min, 20:00–06:00 TRT<br/>+ 12:00 results] --> JOB[Cloud Run Job] --> V
    JOB -->|1 h before first tip-off| P[(pred_games<br/>pred_player_props)]
    P --> G[(grading views)]
    CUR --> G
    G --> WEB[Cloud Run service<br/>+ Firebase Hosting]
    ESPN -->|live scores| WEB
```

* **Scheduling.** The job polls every 15 minutes during the window in which NBA first tip-offs
  happen and predicts the whole slate once, ~1 h before the first game; a done-marker in Cloud
  Storage makes it idempotent and it catches up when the window opens late (early-afternoon games).
* **Integrity of the record.** Predictions are upserted only for games that have not started, so a
  re-run can never overwrite a pre-game prediction; graded through SQL views as results arrive.
* **Back-filled history.** Dates before go-live (Oct 20 – Nov 22) were back-filled walk-forward
  (`engine/backfill.py`), stored as `model_version = 'v3-backfill'` and excluded from live
  performance numbers.
* **Serving.** Website on Cloud Run (scale-to-zero, read-only service account) behind Firebase
  Hosting; stale-while-revalidate caching, start-up warm-up and parallel BigQuery/ESPN fetches.
  No credentials in any image; everything runs within the free tier with a budget alert.

---

## 7. Findings

* **The market is a hard benchmark.** Out-of-sample, the closing line beats the model on margin
  and log-loss; the optimal blend weight on 2026-27 was close to 1. The model is competitive, not
  dominant — and the site reports that openly.
* **Favorites are picked because they win.** In games where the model gave the underdog ~40 %, the
  underdog won 40 % of the time (97 games); across 38 nights it expected 2.5 upsets per night and
  saw 2.4 — it prices upsets correctly, it just can't know which game they come from.
* **Blowouts are real but already priced.** Starters lose 3.7–5.2 minutes in games decided by 20+,
  yet point projections show no bias by *expected* margin — the props model learns it from the
  rating gap.
* **Skew matters for props.** Lines set at the mean are cleared less than half the time
  (49.3 % here), so a well-calibrated model leans Under more often than Over.

## 8. Limitations and next steps

Late scratches after publication are missed; players with no NBA minutes are not projected;
season-level profile metrics already in the warehouse (shot-location mix, USG%, BPM, on/off) are
not yet model features — the next experiment, gated on the same walk-forward test.

## Power BI report

A 7-page Power BI report on the same BigQuery warehouse, for analyst-style reporting: league
trends (pace, scoring, 3-point rate), team standings and efficiency, player stats, a player
season-vs-season comparison, the prediction model's KPIs and automated data quality checks.
Star schema, 76 DAX measures, refreshed directly from BigQuery views. The report is kept in
Git as a Power BI project (PBIP/TMDL) generated from code. Details: [`powerbi/`](powerbi/README.md).

![Power BI league overview](powerbi/screenshots/league_overview.jpg)

---

## Repository

```
etl/        Basketball-Reference scrapers and BigQuery loaders (historical warehouse)
sql/        table schemas and views
engine/     data access, ESPN clients, features, ratings, models, live engine, back-fill, store
models/     training & validation (train.py), trained models (JSON), evaluation report;
            simulate_*/project_* = earlier season-simulation experiments (not used by the live model)
api/        website + JSON API (FastAPI, server-rendered templates)
deploy/     Google Cloud deployment scripts
powerbi/    Power BI report (PBIP), its SQL views and generator script
```

```bash
python models/train.py                        # rebuild features, select, train, write evaluation report
python -m engine.live_engine --days-ahead 1   # predict tomorrow's slate
python -m engine.backfill --start 20261020 --end 20261123
uvicorn api.main:app --reload                 # website on :8000
bash deploy/gcp_deploy.sh                     # prediction job + scheduler
bash deploy/gcp_deploy_web.sh                 # website
```

Data: Basketball-Reference (historical), ESPN (live). For information only — not betting advice.
