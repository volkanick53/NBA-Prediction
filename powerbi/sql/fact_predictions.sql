-- Graded pre-game predictions of the live model (current season), one row per game.
SELECT game_id, game_date, '2026-27' AS season, model_version, home_team, away_team,
       ROUND(home_win_prob, 4) AS home_win_prob,
       ROUND(GREATEST(home_win_prob, 1 - home_win_prob), 4) AS confidence,
       CASE WHEN GREATEST(home_win_prob, 1 - home_win_prob) < 0.6 THEN '50-60%'
            WHEN GREATEST(home_win_prob, 1 - home_win_prob) < 0.7 THEN '60-70%'
            WHEN GREATEST(home_win_prob, 1 - home_win_prob) < 0.8 THEN '70-80%'
            ELSE '80%+' END AS confidence_band,
       predicted_winner,
       IF(actual_home_score IS NULL, 'Pending', 'Graded') AS status,
       IF(winner_correct, 1, 0) AS winner_correct,
       CASE WHEN actual_home_score IS NULL THEN 'Pending'
            WHEN winner_correct THEN 'Correct' ELSE 'Wrong' END AS result,
       pred_spread, actual_spread, pred_total, actual_total,
       spread_abs_error, total_abs_error, brier, log_loss,
       market_spread, market_spread_abs_error
FROM `nba-analytics-503718.nba_analytics.v_game_prediction_results`
