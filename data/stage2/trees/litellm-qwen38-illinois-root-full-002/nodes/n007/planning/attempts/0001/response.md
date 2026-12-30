{
  "directions": [
    {
      "title": "Damped Seasonal Ratio (Blend with Persistence)",
      "hypothesis": "The persistence baseline (n000, MAE 275.23) outperforms the pure seasonal ratio (n007, MAE 283.61), indicating the ratio introduces net noise on the 28 short-lag origins. A damped ratio last_obs*(1+0.5*(ratio-1)) reduces forecast variance while retaining partial seasonal signal, expected to lower MAE on short-lag origins by pulling predictions back toward the more stable persistence anchor.",
      "rationale": "n000 (persistence, MAE 275.23) beats n007 (seasonal ratio, MAE 283.61) by ~8.4 MAE points, demonstrating that the full-strength ratio correction adds more error than it removes across the 28 short-lag validation origins.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days = (target_end_date - last_date).days. For target_lag_days <= 30: find analogue_at_target (closest row to target_end_date - 365d) and analogue_at_last (closest row to last_date - 365d). If analogue_at_last > 5: ratio = analogue_at_target / analogue_at_last; prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0)). Else: prediction = last_obs (persistence fallback for small denominator). For target_lag_days > 30: keep parent logic (prediction = analogue_at_target). Clamp to max(0, prediction). Fallback: if any analogue lookup fails (no rows), use last_obs.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "Prediction is strictly between 34 (persistence) and 64.22 (full ratio 34*102/54), specifically 34*0.5 + 64.22*0.5 = 49.11"
      }
    },
    {
      "title": "Season-Severity-Calibrated Analogue for Long Lag",
      "hypothesis": "For the 7 long-lag origins (161-203 days), the current flu season is complete in the history. Comparing the current season's peak to last year's peak yields a severity ratio that calibrates the annual analogue, using the full current-season trajectory the parent discards. This should improve forecasts when the current season is notably stronger or weaker than the previous year.",
      "rationale": "The parent uses only a single point from last year (analogue_at_target) for long-lag origins, ignoring 83+ rows of current-season data that reveal the season's relative severity. The long_lag case shows a current-season peak of 216 (2024-03-23) versus last year's data available in the 83-row history, providing a calibration signal.",
      "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days. For target_lag_days > 30: (1) Define current season as rows with date >= (last_date's year - 1)-10-01 and date <= last_date. Compute current_peak = max(admissions) in that window. (2) Define last-year season as the same 7-month window shifted back 365 days. Compute last_year_peak = max(admissions) in that window. (3) If last_year_peak > 5: calibration = current_peak / last_year_peak. Else: calibration = 1.0. (4) analogue_at_target = closest row to (target_end_date - 365d). (5) prediction = analogue_at_target * calibration. Clamp to max(0, prediction). For target_lag_days <= 30: keep parent logic unchanged. Fallback: if either season window has no rows, set calibration = 1.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Code enters long-lag branch (lag=203>30), computes current_season_peak from rows in Oct 2023-Apr 2024 (peak>=216 from 2024-03-23), computes last_year_peak from Oct 2022-Apr 2023 rows, and outputs analogue_at_target(72) * calibration_factor, which is finite and nonnegative"
      }
    }
  ]
}