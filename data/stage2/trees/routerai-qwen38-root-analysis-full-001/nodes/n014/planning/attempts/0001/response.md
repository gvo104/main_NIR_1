{
  "directions": [
    {
      "title": "Seasonal ratio adjustment for short-lag",
      "hypothesis": "During the autumn rise and spring fall phases, admissions change week-over-week in a seasonally predictable pattern. Pure persistence ignores this change. Scaling the last observation by the ratio of last year's target-week value to last year's same-offset value captures the typical seasonal acceleration or deceleration, reducing MAE on the 28 short-lag origins where the target is 1-2 weeks ahead.",
      "rationale": "In the short_lag case, admissions rose from 2776 (2023-11-11) to 4387 (2023-11-25) last year, a ratio of 1.58. The parent's pure persistence predicts 2516 for 2024-11-23, but the seasonal pattern suggests the value should be higher (~3975). The 28 short-lag origins (14-day lag) dominate the score at 80% of origins.",
      "implementation_instructions": "Read history.csv and task.json as before. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: compute seasonal_last_date = last_obs_date - 364 days, seasonal_target_date = target_end_date - 364 days. Find the observation in history closest to seasonal_last_date (within 21 days); call its value v1. Find the observation closest to seasonal_target_date (within 21 days); call its value v2. If v1 > 0 and v2 is found: ratio = v2 / v1; prediction = last_obs_value * ratio. Fallbacks: if v1 is not found or v1 == 0, use persistence (last_obs_value). If v2 is not found, use persistence. If ratio > 5 or ratio < 0.2, clip to [0.2, 5] to avoid extreme extrapolation. If lag_days > 28: use the parent's seasonal naive logic unchanged (nearest obs to target_end_date - 364 within 28 days, then month-mean fallback, then overall mean). Ensure prediction is finite and nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Short-lag branch taken (lag=14). Seasonal ratio = 4387/2776 ≈ 1.58. Prediction ≈ 2516 × 1.58 ≈ 3975, which is greater than the parent's persistence value of 2516."
      }
    },
    {
      "title": "Seasonal intensity scaling for long-lag",
      "hypothesis": "Flu seasons vary in peak intensity year over year. The raw 52-week-prior value assumes the current season will match last year's intensity. Scaling the seasonal naive by the ratio of the current season's peak to last year's same-season peak corrects for this year-over-year intensity difference, improving forecasts on the 7 long-lag origins (161-203 day lag) where the last observation is from a different season.",
      "rationale": "In the long_lag case, the 2023-24 season peaked at 5911 (2024-03-23), which is substantially higher than typical. The raw seasonal naive gives 3422 (from 2023-11-18), but if the 2023-24 season is ~40-50% stronger than 2022-23, the November 2024 value should be proportionally higher than 3422.",
      "implementation_instructions": "Read history.csv and task.json. Compute lag_days. If lag_days > 28 (long-lag branch): (1) Find seasonal_naive_value as in parent (nearest obs to target_end_date - 364 within 28 days). (2) Identify the current season's peak: find the maximum admissions value in history for dates within 180 days before target_end_date (i.e., the most recent flu season). Call this current_peak. (3) Identify last year's same-season peak: find the maximum admissions value in history for dates within 180 days before (target_end_date - 364 days). Call this prior_peak. (4) If prior_peak > 0: intensity_ratio = current_peak / prior_peak; clip to [0.5, 2.0]; prediction = seasonal_naive_value * intensity_ratio. Fallbacks: if prior_peak is not found or prior_peak == 0, use seasonal_naive_value directly. If current_peak is not found (history too short), use seasonal_naive_value. If lag_days <= 28: use the parent's persistence logic unchanged. Ensure prediction is finite and nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2024-03-23"],
        "expected": "Long-lag branch taken (lag=203). Seasonal naive = 3422 (from 2023-11-18). Current season peak = 5911 (2024-03-23). Prior season peak found in 2022-23 data. Prediction = 3422 × (5911/prior_peak), expected to exceed 3422 since the 2023-24 season is stronger."
      }
    }
  ]
}