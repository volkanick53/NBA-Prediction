# NBA Analytics Power BI report

A 7-page Power BI report built on the project's BigQuery warehouse.

![League overview](screenshots/league_overview.jpg)

![Team standings](screenshots/team_standings.jpg)

![Player stats](screenshots/player_stats.jpg)

![Season comparison](screenshots/season_comparison.jpg)

| Page | What it shows |
| --- | --- |
| League Overview | League KPIs and trends by season: pace, scoring, 3-point attempt rate, home win % |
| Team Standings | Record, net rating, offensive and defensive rating per 100 possessions |
| Team Detail | One team: home vs away, margin by month, player stats |
| Player Stats | Player leaderboard (10+ games) and scoring volume vs efficiency |
| Season Comparison | One player, two seasons picked side by side: values, change and % change, plus the career trend |
| Model Performance | The prediction model tracked as KPIs: accuracy, calibration, Brier score, margin error |
| Data Quality | 9 automated checks run on every export (reconciliation, completeness, validity) |

## Data model

Star schema: `fact_team_games` and `fact_player_games` (plus `fact_predictions` and
`data_quality_checks`) related to `dim_team`, `dim_player`, `dim_season` and a DAX `dim_date`. The season comparison uses two
disconnected season tables (`compare_season_a`, `compare_season_b`) applied with `TREATAS`.
All 76 measures are DAX, grouped in display folders. A custom theme (`NBA_Analytics_Theme.json`)
sets fonts, colors and table styles; tables use data bars and color scales as conditional formatting.

## Data source and refresh

The model reads BigQuery directly through Power BI's Google BigQuery connector. Each query in
`powerbi/sql/` is deployed as a view (`nba_analytics.pbi_<name>`), and each table in the model
reads one view. The project id is the `BigQueryProject` parameter.

To see the latest data, open `NBA Analytics.pbip` on any machine, click **Refresh** and sign in
with a Google account that can read the project. No Python or key file is needed on that machine.

After changing a query in `powerbi/sql/`:

```powershell
python powerbi/create_views.py   # deploys powerbi/sql/*.sql as BigQuery views
python powerbi/build_pbip.py     # regenerates the PBIP (TMDL model + PBIR report) from code
```

`build_pbip.py` reads column types from local CSV extracts; refresh those with
`python powerbi/export_data.py` when a query's columns change.
