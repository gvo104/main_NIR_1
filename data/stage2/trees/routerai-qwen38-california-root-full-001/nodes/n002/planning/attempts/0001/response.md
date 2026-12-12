{
  "directions": [
    {
      "title": "Seasonal ratio scaling for short lag",
      "hypothesis": "The current season's intensity relative to the prior year at the same calendar position is a stable ratio that can scale the prior-year target-week value to predict the current target. Expected effect: for short-lag origins where the season is building, this produces a prediction higher than pure persistence (which ignores the seasonal shape), reducing MAE when the target week is in the rising or peak phase. When the ratio is near 1, it converges to the prior-year value; when the season is weaker, it scales down appropriately.",
      "rationale": "In the short_lag case, the last observation (2024-11-09, value 142) is only 61% of the prior-year same-position value (2023-11-11, value 231), yet the prior-year target-week value (2023-11-25) is 459. Pure persistence outputs 142, discarding the seasonal shape information that suggests the target week should be substantially higher than the last observed week if the season follows a similar trajectory.",
      "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv, sort by date. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28 (short lag): a) Compute prior_year_ref = last_obs_date - 364 days. Find the observation in history closest to prior_year_ref (within 14 days). Call its value 'ref_prior'. b) Compute prior_year_target = target_end_date - 364 days. Find the observation in history closest to prior_year_target (within 14 days). Call its value 'target_prior'. c) If both found and ref_prior > 0: ratio = last_value / ref_prior; prediction = target_prior * ratio. d) If ref_prior is 0 or not found, or target_prior not found: fall back to persistence (last_value). 4. If lag_days > 28 (long lag): a) Find observation closest to (target_end_date - 364 days) within 7 days. If found, use its value. b) Otherwise use median of all observations. 5. Clamp to [0, inf]. If no observations, output 0. Fallback for zero denominators: if ref_prior == 0, use persistence.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Prediction equals 459 * (142/231) ≈ 282, which is strictly greater than the persistence value 142 and less than the prior-year target 459, confirming the seasonal ratio branch was taken."
      }
    },
    {
      "title": "Linear trend extrapolation blended with persistence",
      "hypothesis": "Weekly influenza admissions during the rising phase exhibit positive momentum; a linear trend fitted to the last 6 weeks extrapolated to the target date captures this acceleration that pure persistence ignores. Blending 50/50 with persistence dampens overshoot when the trend reverses. Expected effect: for short-lag origins in the rising phase, the prediction exceeds persistence and tracks the true upward trajectory; for flat or declining phases, the blend stays close to persistence, limiting downside risk.",
      "rationale": "In the short_lag case, the last six values (30, 30, 70, 130, 89, 142) show a clear upward trend with a positive linear slope of approximately 3.25 admissions/week. Extrapolating 2 weeks forward gives ~184, well above the persistence value of 142. The parent's pure persistence discards this momentum signal entirely.",
      "implementation_instructions": "1. Read task.json and history.csv as before. Compute lag_days. 2. If lag_days <= 28 (short lag): a) Take the last min(6, n) observations. b) If n >= 3: assign x = 0, 7, 14, ... (weeks from the first of the window) and y = admissions values. Fit OLS line y = a + b*x using numpy.polyfit(x, y, 1). Compute x_target = (target_end_date - first_date_in_window).days. trend_pred = a + b * x_target. Clamp trend_pred to >= 0. c) persistence = last_value. d) If b > 0 (upward trend): prediction = 0.5 * trend_pred + 0.5 * persistence. If b <= 0: prediction = persistence (do not extrapolate downward trends aggressively). e) If n < 3: prediction = persistence. 3. If lag_days > 28 (long lag): same as parent (prior-year same-week within 7 days, else median). 4. Clamp to [0, inf]. If no observations, output 0. Fallback: if numpy.polyfit fails or produces non-finite values, use persistence.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-10-26", "2024-10-19"],
        "expected": "With last 6 values (30,30,70,130,89,142) the slope is positive (~3.25/wk), so the upward-trend branch is taken. Prediction = 0.5*~184 + 0.5*142 ≈ 163, which is strictly greater than persistence (142), confirming the trend branch activated."
      }
    }
  ]
}