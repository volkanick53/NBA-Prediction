-- One row per season.
SELECT season,
       CAST(SUBSTR(season, 1, 4) AS INT64) AS season_start_year,
       IF(season = MAX(season) OVER (), 'Current', 'Completed') AS season_status
FROM (SELECT DISTINCT season FROM `nba-analytics-503718.nba_analytics.v_player_games`)
