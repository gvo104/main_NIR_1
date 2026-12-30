{
  "directions": [
    {
      "title": "Damped seasonal blend for long-lag",
      "hypothesis": "The annual analogue over-predicts on long-lag origins relative to pure persistence (parent MAE 416.54 > persistence baseline 407.74, difference attributable to 7 long-lag origins). A convex blend of the recent level and the annual analogue reduces the variance of the extreme seasonal jump while retaining the seasonal signal, expected to lower MAE on those 7 origins.",
      "rationale": "Ancestor n000 (pure persistence, MAE 407.74) outperforms the parent (MAE 416.54) by ~9 points. Since the only difference is the long-lag branch (7 origins), the annual analogue must be systematically worse than persistence on those origins. In the long_lag fixed case, the analogue (2023-11-18, value 652) is 2.5x the recent level (266), suggesting the raw analogue is too extreme.",
      "implementation_instructions": "1. Read task.json for target_end_date and history.csv as in parent. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. If target_lag_days <= 14: prediction = last observation (unchanged from parent). 4. If target_lag_days > 14: (a) Find the annual analogue date = target_end_date - 364 days; locate the closest observation in history to that date (same as parent). (b) Compute recent_level = last observation value. (c) prediction = 0.6 * recent_level + 0.4 * analogue_value. 5. Fallback: if n_rows < 53 or analogue date has no match within 21 days, fall back to persistence (last observation). 6. Safety: if prediction is not finite or negative, use median. 7. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2023-11-18"],
        "expected": "Prediction is a convex combination of recent value 266 and analogue ~652, yielding a value strictly between 266 and 652 (approximately 422 with 0.6/0.4 weights)."
      }
    },
    {
      "title": "Recency-weighted 3-week average for short-lag",
      "hypothesis": "The single last observation is noisy at 1-week-ahead horizons (e.g., 347 in the short_lag case is a spike relative to prior weeks 101, 113). A recency-weighted average of the last 3 observations reduces single-week variance while preserving the most recent signal, expected to lower MAE on the 28 short-lag origins.",
      "rationale": "In the short_lag fixed case, the last observation (347 on 2024-11-09) is 3.4x the prior two weeks (101, 113), suggesting high week-to-week noise. The parent uses only this single spike value. A weighted average (weights 0.5, 0.3, 0.2 for most-recent to oldest) would yield ~187, closer to the underlying level.",
      "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute target_lag_days. 3. If target_lag_days <= 14: (a) Take the last 3 observations (or all if fewer than 3 rows). (b) Apply weights [0.5, 0.3, 0.2] from most recent to oldest (if only 2 rows: [0.7, 0.3]; if 1 row: [1.0]). (c) prediction = weighted sum. 4. If target_lag_days > 14: use the damped blend from direction 1 (0.6 * recent + 0.4 * analogue) or fall back to persistence if analogue unavailable. 5. Fallback: if fewer than 1 row, prediction = 0. 6. Safety: if prediction not finite or negative, use median. 7. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Prediction is the weighted average 0.5*347 + 0.3*101 + 0.2*113 = 186.8, which lies strictly between the min (101) and max (347) of the last 3 observations and is substantially below the parent's value of 347."
      }
    }
  ]
}