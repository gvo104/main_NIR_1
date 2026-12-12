{
  "directions": [
    {
      "title": "Seasonal-ratio short-lag forecast",
      "hypothesis": "The prior-year same-week value encodes the seasonal position in the flu epidemic curve, a stronger signal than a 3-point OLS slope for short-lag. Replacing slope extrapolation with a seasonal-ratio adjustment of the current recent level should reduce MAE on the 28 short-lag origins by anchoring the forecast to the epidemic shape rather than noisy week-to-week movement.",
      "rationale": "In the short_lag case, the last three values are 130, 89, 142 — the OLS slope is dominated by the dip at 89 and extrapolates to ~138, while the prior-year same-week (2023-11-25) is 459, indicating the season is ramping up sharply. The OLS trend discards this seasonal context entirely.",
      "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv. Sort by date. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: (a) prior_target_date = target_end_date - timedelta(days=364). (b) Find the observation with date closest to prior_target_date; call its value py_target. If no observation within 14 days of prior_target_date, fall through to fallback. (c) Compute current_recent_mean = mean of the last 4 observations (or all if n<4). (d) Find the observation with date closest to (prior_target_date - timedelta(days=28)); call it py_recent_anchor. Find all observations within ±14 days of py_recent_anchor; call their mean py_recent_mean. (e) If py_target > 0 and py_recent_mean > 0: seasonal_ratio = py_target / py_recent_mean; prediction = current_recent_mean * seasonal_ratio. (f) Fallback (if py_target or py_recent_mean unavailable or zero): prediction = current_recent_mean. 4. If lag_days > 28: find observation closest to (target_end_date - 364 days); prediction = that value. Fallback: overall median. 5. Clamp prediction to max(0, prediction). Ensure finite; if not, use overall median. 6. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "Method enters the lag_days<=28 branch, finds prior-year target at 2023-11-25 (value 459), computes a seasonal_ratio > 1, and produces a forecast strictly greater than the recent 4-week mean of ~93.25."
      }
    },
    {
      "title": "Level-adjusted seasonal index for long-lag",
      "hypothesis": "The raw prior-year same-week value assumes the current season has the same overall intensity as the prior year. Scaling it by the ratio of current overall median to prior-year overall median accounts for interannual level shifts, which should reduce error on the 7 long-lag origins where the last observation is 161-203 days stale and the raw prior-year value may be mis-scaled.",
      "rationale": "In the long_lag case, the last observation (2024-04-27, value 151) is from spring while the target (2024-11-16) is in peak flu season. The prior-year same-week (2023-11-18, value 360) is the right seasonal anchor, but if the 2024 season is milder or more intense overall, the raw 360 will be biased. A level adjustment using the ratio of current to prior-year medians corrects this.",
      "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv. Sort by date. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days > 28: (a) prior_target_date = target_end_date - timedelta(days=364). (b) Find observation closest to prior_target_date; call it py_target_val. If none within 21 days, fall to fallback. (c) Determine the prior-year window: all observations in history whose dates fall within [prior_target_date - 182 days, prior_target_date + 182 days]. Call their median py_median. (d) Compute current_median = median of all observations in history. (e) If py_target_val > 0 and py_median > 0 and len(prior-year window) >= 4: level_ratio = current_median / py_median; prediction = py_target_val * level_ratio. (f) Fallback (if prerequisites not met): prediction = py_target_val if available, else current_median. 4. If lag_days <= 28: prediction = mean of last 4 observations (simple recent-level baseline). 5. Clamp to max(0, prediction). Ensure finite; if not, use current_median. 6. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Method enters the lag_days>28 branch, finds prior-year target at 2023-11-18 (value 360), computes a level_ratio from current and prior-year medians, and produces a forecast within the range [0.5*360, 2*360] = [180, 720]."
      }
    }
  ]
}