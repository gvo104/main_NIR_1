{
  "directions": [
    {
      "title": "Weighted recent average for short-lag",
      "hypothesis": "Replacing pure persistence with a weighted average of the last 3 observations (0.6/0.25/0.15) reduces sensitivity to single-week noise while retaining responsiveness to the current epidemic level. Expected to lower MAE on the 28 short-lag origins where the parent uses the last observation alone.",
      "rationale": "In the short_lag case the last six values are 30, 30, 70, 130, 89, 142. The drop from 130 to 89 followed by a jump to 142 shows week-to-week variability around a rising trend; a weighted average smooths this without lagging behind the level.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute gap_days. If gap_days <= 28: take the last up-to-3 observations (most recent first). If 3 available: prediction = 0.6*v1 + 0.25*v2 + 0.15*v3. If 2 available: prediction = 0.7*v1 + 0.3*v2. If 1 available: prediction = v1 (persistence fallback). If 0: prediction = 0. If gap_days > 28: keep the parent's prior-year analogue logic unchanged. Ensure prediction is finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "prediction = 0.6*142 + 0.25*89 + 0.15*130 = 126.95, which differs from the parent's persistence value of 142"
      }
    },
    {
      "title": "Seasonal median aggregation for long-lag",
      "hypothesis": "Replacing the single nearest prior-year observation with the median of all observations within ±14 days of the prior-year candidate date provides a more robust seasonal baseline by averaging out single-week anomalies. Expected to reduce variance in forecasts across the 7 long-lag origins.",
      "rationale": "In the long_lag case the prior-year candidate 2023-11-18 has value 360, but the full 83-row history (2022-10-01 to 2024-04-27) contains multiple November 2023 observations. Using their median instead of one point reduces the risk that a single anomalous week dominates the forecast.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute gap_days. If gap_days <= 28: keep the parent's persistence logic unchanged. If gap_days > 28: compute cand = target_end_date - 364 days. Find all rows with |date - cand| <= 14 days. If count >= 2: prediction = median of those admissions. If count == 1: prediction = that single value. If count == 0: fall back to the parent's existing chain (median within 28 days, then overall median, then 0). Ensure prediction is finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "prediction is the median of all history rows within ±14 days of 2023-11-18; with the calendar row 2023-11-18=360 and adjacent Nov-2023 rows present in the 83-row history, the result is a median near 360 rather than exactly 360"
      }
    }
  ]
}