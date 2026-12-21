-- Automated data quality checks; one row per check, shown on the Data Quality page.
WITH box AS (
  SELECT game_id, team, SUM(pts) AS pts, COUNT(*) AS players
  FROM `nba-analytics-503718.nba_analytics.v_player_games` GROUP BY 1, 2
),
games AS (
  SELECT game_id, season, home_team AS home, away_team AS away, home_score AS hs, away_score AS aws
  FROM `nba-analytics-503718.nba_analytics.fact_game_summaries`
  UNION ALL
  SELECT game_id, season, home, away, CAST(home_pts AS INT64), CAST(away_pts AS INT64)
  FROM `nba-analytics-503718.nba_analytics.espn_game_results` WHERE home_pts IS NOT NULL
),
pg AS (SELECT * FROM `nba-analytics-503718.nba_analytics.v_player_games`),
reg AS (
  SELECT season, team, COUNT(*) AS n
  FROM (SELECT DISTINCT pg.season, pg.game_id, pg.team
        FROM pg
        JOIN (SELECT game_id, ROW_NUMBER() OVER (PARTITION BY season ORDER BY game_date, game_id) AS rn
              FROM (SELECT DISTINCT season, game_id, game_date FROM pg)) ph USING (game_id)
        WHERE ph.rn <= 1230 AND pg.season != '2026-27')
  GROUP BY 1, 2
),
checks AS (
  SELECT 1 AS check_order, 'Box score totals match final score' AS check_name, 'Accuracy' AS category,
         COUNT(*) AS records_checked,
         COUNTIF(bh.pts != g.hs OR ba.pts != g.aws) AS issues
  FROM games g
  JOIN box bh ON bh.game_id = g.game_id AND bh.team = g.home
  JOIN box ba ON ba.game_id = g.game_id AND ba.team = g.away
  UNION ALL
  SELECT 2, 'Every game has box scores for both teams', 'Completeness', COUNT(*),
         COUNTIF(bh.game_id IS NULL OR ba.game_id IS NULL)
  FROM games g
  LEFT JOIN box bh ON bh.game_id = g.game_id AND bh.team = g.home
  LEFT JOIN box ba ON ba.game_id = g.game_id AND ba.team = g.away
  UNION ALL
  SELECT 3, 'No duplicate player-game rows', 'Uniqueness', COUNT(*),
         COUNT(*) - COUNT(DISTINCT CONCAT(game_id, '|', player_id))
  FROM pg
  UNION ALL
  SELECT 4, 'Shooting stats are consistent (made <= attempted)', 'Validity', COUNT(*),
         COUNTIF(fgm > fga OR fg3m > fg3a OR ftm > fta OR fg3m > fgm)
  FROM pg
  UNION ALL
  SELECT 5, 'Points equal 2*FGM + FG3M + FTM', 'Validity', COUNT(*),
         COUNTIF(pts != 2 * fgm + fg3m + ftm)
  FROM pg
  UNION ALL
  SELECT 6, 'Rebounds equal ORB + DRB', 'Validity', COUNT(*), COUNTIF(trb != orb + drb)
  FROM pg
  UNION ALL
  SELECT 7, 'Missing plus/minus values', 'Completeness', COUNT(*), COUNTIF(plus_minus IS NULL)
  FROM pg
  UNION ALL
  SELECT 8, 'Player IDs mapped across sources (ESPN to master ID)', 'Consistency', COUNT(*),
         COUNTIF(player_id IS NULL)
  FROM pg
  UNION ALL
  SELECT 9, 'Each team has 82 regular-season games (completed seasons)', 'Completeness', COUNT(*),
         COUNTIF(n != 82)
  FROM reg
)
SELECT check_order, check_name, category, records_checked, issues,
       IF(issues = 0, 'Pass', 'Review') AS status,
       ROUND(100 * SAFE_DIVIDE(issues, records_checked), 3) AS issue_pct
FROM checks
ORDER BY check_order
