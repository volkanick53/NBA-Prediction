-- One row per team per game, aggregated from player box scores (all seasons, one consistent method).
-- Possessions use the standard estimate FGA - ORB + TOV + 0.44 * FTA.
-- The source labels every game "Regular Season"; the first 1,230 games of a season
-- (30 teams x 82 / 2) are the regular season and later games are the postseason.
WITH box AS (
  SELECT season, game_id, game_date, team, opp, is_home,
         SUM(pts) pts, SUM(fgm) fgm, SUM(fga) fga, SUM(fg3m) fg3m, SUM(fg3a) fg3a,
         SUM(ftm) ftm, SUM(fta) fta, SUM(orb) orb, SUM(drb) drb, SUM(trb) trb,
         SUM(ast) ast, SUM(stl) stl, SUM(blk) blk, SUM(tov) tov, SUM(pf) pf,
         SUM(minutes) / 5 AS game_minutes
  FROM `nba-analytics-503718.nba_analytics.v_player_games`
  GROUP BY 1, 2, 3, 4, 5, 6
),
phase AS (
  SELECT game_id,
         IF(ROW_NUMBER() OVER (PARTITION BY season ORDER BY game_date, game_id) <= 1230,
            'Regular Season', 'Postseason') AS game_phase
  FROM (SELECT DISTINCT season, game_id, game_date FROM box)
)
SELECT t.season, t.game_id, t.game_date, p.game_phase,
       t.team, t.opp, IF(t.is_home, 'Home', 'Away') AS home_away,
       t.pts, o.pts AS opp_pts, t.pts - o.pts AS margin,
       IF(t.pts > o.pts, 1, 0) AS win, IF(t.pts < o.pts, 1, 0) AS loss,
       IF(t.game_minutes > 48.5, 1, 0) AS overtime,
       ROUND(t.game_minutes, 1) AS game_minutes,
       t.fgm, t.fga, t.fg3m, t.fg3a, t.ftm, t.fta, t.orb, t.drb, t.trb,
       t.ast, t.stl, t.blk, t.tov, t.pf,
       o.fgm AS opp_fgm, o.fga AS opp_fga, o.fg3m AS opp_fg3m, o.fta AS opp_fta,
       o.orb AS opp_orb, o.drb AS opp_drb, o.tov AS opp_tov,
       ROUND(t.fga - t.orb + t.tov + 0.44 * t.fta, 2) AS possessions,
       ROUND(o.fga - o.orb + o.tov + 0.44 * o.fta, 2) AS opp_possessions
FROM box t
JOIN box o ON o.game_id = t.game_id AND o.team = t.opp
JOIN phase p ON p.game_id = t.game_id
ORDER BY t.game_date, t.game_id, t.team
