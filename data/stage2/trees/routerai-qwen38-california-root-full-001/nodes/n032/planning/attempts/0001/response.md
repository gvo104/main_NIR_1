{
  "directions": [
    {
      "title": "Lag-stratified persistence and prior-year",
      "hypothesis": "The parent's additive blend (0.9/0.7 weight on recent) dilutes both the short-lag persistence signal and the long-lag seasonal signal. Using pure persistence for short-lag origins and the prior-year same-week value directly for long-lag origins should reduce MAE by removing the dilution that pulls forecasts away from the most informative anchor in each regime.",
      "rationale": "Ancestor n002 (pure last-observation persistence) achieved MAE 516.03 versus the parent's 583.84, and 28 of 35 origins are short-lag (14-day gap), meaning the blend's 0.1 prior-year contamination on the majority of origins is net-negative.",
      "implementation_instructions": "Read task.json for target_end_date and history.csv. Sort by date. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28: prediction = median of the last min(2, n) admissions values (persistence). If lag_days > 28: compute prior_date = target_end_date - 364 days; find the row in history whose date is within 14 days of prior_date (minimum absolute difference); if found, prediction = that row's admissions value; if not found (no observation within 14 days), fall back to prediction = median of last min(2, n) admissions. Clamp prediction to max(0, prediction). If history is empty, prediction = 0.0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "lag_days = (2024-11-23 - 2024-11-09).days = 14 <= 28, so branch takes persistence: prediction = median(89, 142) = 115.5"
      }
    },
    {
      "title": "Clamped multiplicative seasonal ratio for long-lag",
      "hypothesis": "For long-lag origins the last observation is from a different season (e.g., spring tail vs. winter target), so an additive blend between them is mechanistically mismatched. A multiplicative ratio (current-season level divided by prior-year level at the same calendar position) captures relative seasonal intensity and, when clamped to [0.5, 2.0], prevents the extreme ratios that made n006/n015 perform poorly while still adjusting the prior-year target for year-over-year intensity changes.",
      "rationale": "In the long_lag case, the last observation (2024-04-27, value 151) is from late spring while the target (2024-11-16) is in winter; the prior-year winter value is 360 (2023-11-18). The parent's 0.7*151 + 0.3*360 = 213.7 sits between two values from different seasons. A clamped ratio applied multiplicatively to the prior-year target stays anchored to the seasonal baseline while allowing moderate adjustment.",
      "implementation_instructions": "Read task.json for target_end_date and history.csv. Sort by date. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28: prediction = median of last min(2, n) admissions (persistence, same as direction 1). If lag_days > 28: (1) Find prior-year target: prior_date = target_end_date - 364 days; find nearest observation within 14 days; if not found, fall back to persistence. (2) Compute ratio: take the last min(8, n) observations; for each, find the prior-year observation at the same calendar position (date - 364 days, within 14 days); where both exist and prior value > 0, compute ratio_i = current_i / prior_i; if at least one valid ratio exists, scale = clip(median(ratios), 0.5, 2.0); if no valid ratios, scale = 1.0. (3) prediction = scale * prior_year_target_value. Clamp to max(0, prediction). If history is empty, prediction = 0.0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-20", "2024-04-27"],
        "expected": "lag_days = 203 > 28, so long-lag branch. Prior-year target 2023-11-18 (value 360) is found within 14 days. At least one ratio pair exists (e.g., 2024-04-27 vs 2023-04-29: 151/26). Scale is clipped to [0.5, 2.0]. Prediction = scale * 360, which lies in [180, 720]."
      }
    }
  ]
}