{
  "directions": [
    {
      "title": "Most-recent-ratio seasonal forecast",
      "hypothesis": "The median of 4 ratios dilutes the most recent seasonal signal. Using only the most recent valid current/prior-year ratio (as in n007) should recover the ~49 MAE points lost by smoothing, because the latest ratio best captures the current season's intensity relative to the prior year at the target's seasonal position.",
      "rationale": "n007 (single-week ratio, MAE 374.52) outperforms n017 (median of 4 ratios, MAE 423.72) by 49 points, and both outperform the persistence baseline (n000, MAE 370.46) only marginally. The median over 4 weeks averages in stale ratios from earlier in the season when the intensity relationship was different.",
      "implementation_instructions": "1. Read task.json to get target_end_date; read history.csv, sort by date. 2. Compute days_to_target = (target_end_date - last_obs_date).days. 3. If days_to_target > 84 (stale): use prior-year value at target (nearest date within 7 days of target_end_date - 364d); if unavailable, use last observed value. 4. Fresh branch: take the last history row. Find its prior-year counterpart (nearest date within 7 days of last_obs_date - 364d). If found and prior_val > 0, compute ratio = last_val / prior_val. Clip ratio to [0.1, 10]. 5. Find target_prior = value at nearest date within 7 days of target_end_date - 364d. 6. prediction = ratio * target_prior. If target_prior is None, fall back to last_observed_value. 7. Clamp to max(0, prediction); if not finite, set to 0. Write to ./working/prediction.json. Fallback: if no valid ratio (prior_val is None or 0), use persistence (last observed value).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Most recent ratio = 55/88 = 0.625; target prior = 178; prediction = 0.625*178 = 111.25"
      }
    },
    {
      "title": "Peak-ratio seasonal scaling for stale origins",
      "hypothesis": "For the 7 stale origins (161-203 day lag), the parent's fallback uses the raw prior-year target value with no intensity adjustment. Estimating the current season's peak intensity relative to the prior season's peak and scaling the prior-year target by that ratio should capture inter-year intensity shifts that persist through the season, improving forecasts for origins where the last observation is months before the target.",
      "rationale": "In the long_lag case, the current season shows values of 357-411 (Mar-Apr 2024) while the prior-year same-period value is only 37 (2023-04-29), indicating a much more intense current season. The parent's stale fallback would predict 123 (the 2023-11-18 value) with no adjustment, likely underestimating a season that peaked ~10x higher than the prior year at the same calendar point.",
      "implementation_instructions": "1. Read task.json and history.csv as before. 2. Compute days_to_target. 3. If days_to_target <= 84: use the most-recent-ratio method (same as Direction 1 fresh branch). 4. Stale branch (days_to_target > 84): a) Identify the current season window: the last 30 weeks of history (or all history if fewer). b) Identify the prior season window: the 30 weeks immediately before the current season window (i.e., roughly one year earlier). c) current_peak = max(admissions) in current season window. d) prior_peak = max(admissions) in prior season window. e) If prior_peak > 0: intensity_ratio = current_peak / prior_peak, clipped to [0.2, 5.0]. f) target_prior = nearest value within 7 days of target_end_date - 364d. g) prediction = intensity_ratio * target_prior. 5. Fallbacks: if prior_peak is 0 or None, use target_prior directly. If target_prior is None, use last_observed_value. If current season window has fewer than 4 rows, fall back to persistence. 6. Clamp to max(0, prediction); if not finite, set to 0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-06", "2023-11-18", "2023-04-29"],
        "expected": "Stale branch triggered (203>84). Current peak >= 411, prior-year same-period value is 37, so intensity_ratio >> 1. Prediction = ratio * 123, which should be substantially greater than 123 (the parent's stale fallback output)."
      }
    }
  ]
}