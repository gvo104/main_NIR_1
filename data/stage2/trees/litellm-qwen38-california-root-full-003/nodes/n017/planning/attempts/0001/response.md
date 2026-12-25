{
  "directions": [
    {
      "title": "Exponentially Weighted Recent Average for Short-Lag Origins",
      "hypothesis": "Replacing single-value persistence with an EWA of the last 4 observations (decay 0.7) reduces the impact of single-week anomalies on the 28 short-lag origins (80% of total score), lowering overall MAE by smoothing noise while retaining responsiveness to the current level.",
      "rationale": "The parent uses only the last observation for short-lag origins, discarding all other recent information. The short_lag case shows values 30, 30, 70, 130, 89, 142 where the last value (142) may overstate the typical level; an EWA would produce a value between 89 and 142, reducing variance across the 28 short-lag origins.",
      "implementation_instructions": "For lag_days <= 28: take the last min(4, n) retained observations in chronological order. Compute EWA with decay factor 0.7: assign weights [0.7^(k-1) for k in 1..m] where m is the number of observations (most recent gets weight 1.0, next 0.7, etc.), normalize weights to sum to 1, and compute the weighted sum of admissions. Fallback: if n < 2, use the single available value. If n == 0, write 0.0. For lag_days > 28, retain the parent's seasonal anchor logic unchanged (exact same-week-last-year, then ±14 day median, then closest observation).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Prediction is strictly between 89 and 142 (the min and max of the last 3 values), confirming EWA was applied rather than persistence which would yield exactly 142."
      }
    },
    {
      "title": "Seasonal Week-over-Week Ratio Adjustment for Short-Lag Origins",
      "hypothesis": "Multiplying the last observation by the week-over-week ratio observed at the same calendar position last year captures the typical seasonal acceleration or deceleration, improving forecasts when flu admissions are in a growth or decay phase at the target week.",
      "rationale": "The parent discards seasonal dynamics at the target week. The short_lag calendar_rows show 2023-11-11 (231) and 2023-11-25 (459), indicating strong week-over-week growth at that time of year, suggesting the target week (2024-11-23) likely exceeds the last observed value of 142. A seasonal ratio would capture this pattern.",
      "implementation_instructions": "For lag_days <= 28: compute target_ly = target_end_date - 364 days. Search retained history for an observation with date == target_ly (val_a) and date == target_ly - 7 days (val_b). If both exist and val_b > 0, set pred = last_obs * (val_a / val_b). Fallback: if either date is missing or val_b == 0, use persistence (last_obs). For lag_days > 28, retain the parent's seasonal anchor logic unchanged. Ensure pred is finite and nonnegative before writing.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11"],
        "expected": "The seasonal ratio branch is taken: 2023-11-11 exists in calendar_rows with value 231, and 2023-11-04 should exist in the 111-row history. Prediction equals 142 * (231 / admissions_on_2023-11-04), which differs from the persistence value of 142."
      }
    }
  ]
}