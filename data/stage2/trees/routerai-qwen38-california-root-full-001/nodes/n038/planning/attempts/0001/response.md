{
  "directions": [
    {
      "title": "Two-week average for short-lag",
      "hypothesis": "Weekly flu admissions contain reporting noise (holidays, delayed counts). Averaging the last two weeks reduces variance of the predictor without meaningful bias because flu admissions evolve smoothly on weekly timescales. Expected effect: modest MAE reduction on the 28 short-lag origins by damping single-week spikes or dips.",
      "rationale": "The parent's short-lag branch is pure persistence (last value only). The ancestor n003 (3-week OLS slope, MAE 541) showed that aggressive trend extrapolation hurts, and n008 (seasonal-ratio, MAE 589) showed that seasonal scaling is poorly calibrated. A 2-week mean is the mildest smoothing that still reduces single-observation noise, sitting between persistence and the harmful slope approaches.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv as in the parent. Sort by date, coerce admissions to numeric. Compute lag_days = (target_end_date - last_finite_obs_date).days. If lag_days <= 28: take the last two finite admissions values (second-to-last and last); prediction = their arithmetic mean. If only one finite value exists, use it (persistence fallback). If lag_days > 28: keep the parent's long-lag logic unchanged (prior-year same-week within 21 days, else mean of last 4 finite values). Final safety: if prediction is not finite or negative, use median of all finite admissions; floor at 0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "Short-lag branch taken (lag_days=14 <= 28); prediction equals (89+142)/2 = 115.5"
      }
    },
    {
      "title": "Seasonal-ratio scaled prior-year for long-lag",
      "hypothesis": "The prior-year same-week value assumes identical inter-seasonal severity. When the current season is running at a different level than last year (e.g., 2023-24 peak was much higher than 2022-23), the raw prior-year value is biased. Scaling by the ratio of current-season-to-prior-season at a comparable calendar week corrects this bias. Expected effect: reduced MAE on the 7 long-lag origins where seasonal severity differs year-over-year.",
      "rationale": "In the long_lag fixed input, the last observation (2024-04-27, value 151) is ~5.8x the same calendar week in the prior season (2023-04-29, value 26), indicating the 2023-24 season was far more severe than 2022-23. The parent's raw prior-year value of 360 (2023-11-18) likely under-predicts the 2024-25 November level if severity persists, or the ratio itself signals a structural shift that a flat prior-year value ignores.",
      "implementation_instructions": "Read inputs as in the parent. For short-lag (lag_days <= 28): keep parent's persistence unchanged. For long-lag (lag_days > 28): (1) prior_date = target_end_date - 364 days; find closest finite row to prior_date within 21 days; if found, prior_value = that row's admissions. (2) Compute ratio: find the last finite observation (date_last, val_last). Compute comparable_date = date_last - 364 days. Find closest finite row to comparable_date within 21 days; if found, comparable_value = that row's admissions. If comparable_value > 0: ratio = val_last / comparable_value; clamp ratio to [0.3, 3.0]. prediction = prior_value * ratio. (3) Fallbacks: if no prior_value found (distance > 21 days), use mean of last 4 finite values. If no comparable_value found or comparable_value == 0, use prior_value unadjusted. If prior_value also unavailable, use mean of last 4. Final safety: finite, nonnegative, floor at 0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Long-lag branch taken (lag_days=203 > 28); prior_value=360 (2023-11-18), comparable_value=26 (2023-04-29), ratio=151/26≈5.81 clamped to 3.0; prediction=360*3.0=1080.0"
      }
    }
  ]
}