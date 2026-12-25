{
  "directions": [
    {
      "title": "Damped linear regression for short-lag",
      "hypothesis": "Fitting OLS to the last 5 observations and applying a damped slope (factor 0.7) to predict one step ahead captures the overall trend more stably than the parent's binary same-sign/magnitude>10 test, reducing both under-prediction during sustained rises and over-prediction from single-step extrapolation.",
      "rationale": "The parent's trend check requires both consecutive differences to have the same sign and magnitude >10; in the short_lag case the last three values (130, 89, 142) have opposing signs so the parent falls back to persistence (142), yet the 5-week regression slope is clearly positive (~24/week), indicating an upward trajectory the parent misses.",
      "implementation_instructions": "Steps: (1) Read task.json and history.csv as in the parent. (2) Compute target_lag_days = (target_end_date - last_obs_date).days. (3) If target_lag_days <= 28 (short-lag): take the last min(5, len(df)) admissions values and their dates. If at least 4 points exist, fit OLS y = a + b*x where x is the week index (0-based from oldest of the selected window). Compute prediction = a + b*(n+1) where n is the index of the last observation, then apply damping: prediction = mean(y) + 0.7 * b * (n - mean(x)). If fewer than 4 points, fall back to persistence (last observation). (4) If target_lag_days > 28: keep the parent's seasonal-naive logic unchanged. (5) Clamp to [0, inf) and ensure finite. Required inputs: history.csv, task.json. Fallback: if fewer than 4 valid observations in the short-lag branch, use the last observation (persistence). If the regression produces a negative prediction, clamp to 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-12", "2024-10-19", "2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "The OLS slope over these 5 points is positive (~24/week), so the damped regression prediction exceeds the parent's persistence value of 142, landing in the range 150-170."
      }
    },
    {
      "title": "Seasonal ratio blend for short-lag",
      "hypothesis": "Multiplying the persistence forecast by a damped seasonal growth factor (last year's target-week value divided by last year's value at the same offset from our last observation) captures the expected seasonal acceleration over the 2-week gap, improving forecasts when the flu season is in its rising or falling phase.",
      "rationale": "The parent discards all year-over-year information in the short-lag branch. In the short_lag case, last year's admissions nearly doubled from 2023-11-11 (231) to 2023-11-25 (459), a ratio of ~1.99, indicating strong seasonal growth that pure persistence (142) cannot anticipate.",
      "implementation_instructions": "Steps: (1) Read task.json and history.csv. (2) Compute target_lag_days. (3) If target_lag_days <= 28: compute persistence = last observation. Find the history row closest to (target_end_date - 364 days) and the row closest to (last_obs_date - 364 days). If both exist and the denominator (last-year last-obs value) > 0, compute seasonal_ratio = target_year_value / last_obs_year_value. Clip seasonal_ratio to [0.5, 2.5]. Compute prediction = persistence * (1 - 0.3 + 0.3 * seasonal_ratio) = persistence * (0.7 + 0.3 * seasonal_ratio). If either seasonal reference is missing or denominator is 0, fall back to pure persistence. (4) If target_lag_days > 28: keep parent's seasonal-naive logic. (5) Clamp to [0, inf). Required inputs: history.csv (must contain data from ~52+ weeks before target for the seasonal references), task.json. Fallback: if the seasonal reference rows are not found within ±14 days of the target dates, use pure persistence.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"],
        "expected": "Seasonal ratio = 459/231 ≈ 1.99 (clipped to 2.0); prediction = 142 * (0.7 + 0.3*1.99) ≈ 184, which exceeds the parent's persistence value of 142."
      }
    }
  ]
}