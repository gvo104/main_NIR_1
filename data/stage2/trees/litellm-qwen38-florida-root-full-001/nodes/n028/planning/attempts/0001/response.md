{
  "directions": [
    {
      "title": "Momentum-adjusted persistence for short-lag origins",
      "hypothesis": "In short-lag origins (gap=14 days, 28 of 35), flu admissions often exhibit short-term momentum (accelerating or decelerating seasons). Replacing the single last observation with last_value + 0.3*(last_value - prev_value) captures immediate directional change, reducing MAE when the season is trending. Expected effect: lower error on origins where the last 2 weeks show a consistent direction.",
      "rationale": "The short_lag recent rows show a sharp uptrend: 101 (2024-11-02) then 347 (2024-11-09). The parent uses only the last value (347) as persistence. A momentum term (0.3 * 246 = 74) would push the persistence estimate to ~421, better tracking the accelerating season. Since 28/35 origins are short-lag, even a small improvement here dominates the overall MAE.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute gap_days as before. 3. If gap_days <= 30: compute momentum_value = last_value + 0.3 * (last_value - prev_value), where prev_value is the second-to-last observation. Fallback: if n_rows < 2, use last_value. If prev_value is 0, use last_value (avoid division issues). 4. If gap_days > 30: use last_value as persistence (unchanged from parent). 5. Compute seasonal_value exactly as in the parent (closest row to target_end_date - 364 days, within 21 days, else median). 6. weight = max(0.0, 1.0 - gap_days / 90.0). 7. prediction = weight * momentum_value + (1 - weight) * seasonal_value. 8. Safety: if not finite or negative, use median. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02"],
        "expected": "Momentum component = 347 + 0.3*(347-101) = 420.8, which is greater than the parent's persistence value of 347. The final prediction should be > 0.844*347 + 0.156*seasonal (parent's value)."
      }
    },
    {
      "title": "Damped ratio-scaled seasonal for long-lag origins",
      "hypothesis": "In long-lag origins (gap >= 100 days, 7 of 35), the parent uses the raw 1-year analogue. If this year's flu intensity differs from last year's, the raw analogue is biased. Scaling by a damped ratio of this year's recent average to last year's same-period average corrects for inter-annual intensity shifts. Expected effect: lower error on long-lag origins where the season is running at a different level than the prior year.",
      "rationale": "In the long_lag case, the last observation (2024-04-27) is 266 while the same period last year (2023-04-29) is 137, a ratio of ~1.94. This suggests 2024 is running ~2x hotter than 2023. The raw 1-year analogue (652 at 2023-11-18) would under-predict if this intensity difference persists into fall. A damped ratio (0.5 damping) gives 652*1.47 ≈ 958, better tracking the elevated season.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute gap_days. 3. If gap_days < 100: use the parent's logic unchanged (persistence-seasonal blend). 4. If gap_days >= 100: (a) Compute seasonal_value as the row closest to target_end_date - 364 days (within 21 days, else median). (b) Compute recent_avg = mean of last min(4, n) observations. (c) Find the 4 observations in history closest to (last_obs_date - 364 days) within 21 days; compute lastyear_avg = their mean. Fallback: if fewer than 2 such rows exist, set ratio = 1.0 (no scaling). (d) ratio = recent_avg / lastyear_avg. Clip ratio to [0.5, 2.0]. (e) damped_ratio = 1.0 + 0.5 * (ratio - 1.0). (f) prediction = seasonal_value * damped_ratio. 5. Safety: if not finite or negative, use median. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Seasonal base = 652 (2023-11-18). Ratio = 266/137 ≈ 1.94, clipped to 2.0, damped to 1.5. Adjusted prediction = 652 * 1.5 = 978, which is > 652 (parent's prediction for this origin)."
      }
    }
  ]
}