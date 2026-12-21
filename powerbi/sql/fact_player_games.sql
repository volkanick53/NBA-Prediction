-- One row per player per game played (minutes > 0), all seasons.
WITH phase AS (
  SELECT game_id,
         IF(ROW_NUMBER() OVER (PARTITION BY season ORDER BY game_date, game_id) <= 1230,
            'Regular Season', 'Postseason') AS game_phase
  FROM (SELECT DISTINCT season, game_id, game_date
        FROM `nba-analytics-503718.nba_analytics.v_player_games`)
),
team_pts AS (
  SELECT game_id, team, SUM(pts) AS pts
  FROM `nba-analytics-503718.nba_analytics.v_player_games` GROUP BY 1, 2
)
SELECT g.season, g.game_id, g.game_date, p.game_phase, g.player_id, g.team, g.opp,
       IF(g.is_home, 'Home', 'Away') AS home_away,
       IF(tp.pts > op.pts, 1, 0) AS team_win,
       ROUND(g.minutes, 1) AS minutes, g.pts, g.fgm, g.fga, g.fg3m, g.fg3a, g.ftm, g.fta,
       g.orb, g.drb, g.trb, g.ast, g.stl, g.blk, g.tov, g.pf, g.plus_minus
FROM `nba-analytics-503718.nba_analytics.v_player_games` g
JOIN phase p USING (game_id)
JOIN team_pts tp ON tp.game_id = g.game_id AND tp.team = g.team
JOIN team_pts op ON op.game_id = g.game_id AND op.team = g.opp
WHERE g.minutes > 0
