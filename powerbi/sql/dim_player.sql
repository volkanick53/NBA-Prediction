-- One row per player: most recent name and team, career span in the data.
SELECT player_id,
       ARRAY_AGG(player_name ORDER BY game_date DESC LIMIT 1)[OFFSET(0)] AS player_name,
       ARRAY_AGG(team ORDER BY game_date DESC LIMIT 1)[OFFSET(0)] AS latest_team,
       MIN(season) AS first_season, MAX(season) AS last_season,
       COUNT(*) AS games_in_data
FROM `nba-analytics-503718.nba_analytics.v_player_games`
WHERE minutes > 0
GROUP BY player_id
