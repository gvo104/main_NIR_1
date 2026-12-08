{
  "directions": [
    {
      "title": "Log-linear trend on YoY ratio for short-lag",
      "hypothesis": "During the autumn rise phase, admissions grow approximately exponentially while the 52-week-prior seasonal reference is relatively stable, causing the YoY ratio itself to grow exponentially. Fitting log(ratio) = a + b*t and exponentiating the t=0 intercept captures this convex acceleration better than a linear fit on the raw ratio, yielding a higher (and more accurate) prediction when the ratio is trending upward with increasing slope.",
      "rationale": "In the short_lag case, recent admissions show clear exponential growth (287, 261, 548, 1070, 1440, 2516 over 6 weeks). The YoY ratios against their respective 52-week-prior references will therefore be convex (accelerating), and a linear fit on the raw ratio will underestimate the t=0 projection compared to a log-linear fit on the ratio.",
      "implementation_instructions": "Steps: (1) Load history.csv and task.json as in the parent. (2) Compute S_target via find_nearest_value at target_end_date - 364 days with ±14 day window, fallback ±28 days. (3) For short-lag (h ≤ 4 weeks): for each of the last min(6, len(df)) observations, compute its 52-week-prior reference (obs_date - 364 days, ±14 day window) and the ratio obs_value/ref_value if ref_value > 0. (4) For valid (t, ratio) pairs where t = (target_end_date - obs_date).days/7.0, fit OLS on log(ratio) vs t using numpy.polyfit(t_arr, log(r_arr), 1). (5) Project: log_ratio_target = intercept (the t=0 value), ratio_target = exp(log_ratio_target). Clip ratio_target to [0.3, 5.0]. (6) prediction = S_target * ratio_target. Fallbacks: if fewer than 3 valid pairs, use exp(mean(log(ratios))) clipped; if 0 pairs, use S_target directly. If S_target is None or ≤ 0, use month-mean fallback as in parent. For long-lag (h > 4), retain parent's pure S_target. Ensure prediction is finite and nonnegative; clip to 0 if not.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Prediction is finite, nonnegative, and strictly greater than S_target (the nearest value to 2023-11-23 in history), because the log-linear projection of the upward-trending YoY ratio yields ratio_target > 1."
      }
    },
    {
      "title": "Season-intensity-scaled seasonal naive for long-lag",
      "hypothesis": "Flu seasons vary in peak intensity year over year. For long-lag origins (h > 4 weeks) where the parent uses pure seasonal naive (S_target), scaling S_target by the ratio of the most recent season's peak to the prior season's peak adjusts for inter-season intensity variation. When the most recent season was stronger than the prior one, the upcoming season is likely also stronger, and the unscaled S_target underestimates.",
      "rationale": "In the long_lag case, the most recent season (2023-24) peaked at 5911 (2024-03-23) while the prior season (2022-23) peaked at a lower value within the available history (2022-10-01 through 2023-04-27). The ratio of these peaks provides a season-intensity signal that the parent's pure S_target (≈3422) discards entirely.",
      "implementation_instructions": "Steps: (1) Load history.csv and task.json. (2) Compute S_target as in parent (nearest value to target_end_date - 364 days, ±14 then ±28 day window). (3) For long-lag (h > 4 weeks): identify the most recent season peak as the maximum admissions value in the last 26 weeks of available data (or all data if < 26 weeks). Identify the prior season peak as the maximum admissions value in the 26 weeks immediately before the most recent season's start (approximate the most recent season start as the date of the minimum value between the last 52 weeks and the end of data; if no clear minimum, use the first 26 weeks of the last 52 weeks as the prior season window). (4) Compute intensity_ratio = recent_peak / prior_peak. Clip to [0.5, 2.0]. (5) prediction = S_target * intensity_ratio. Fallbacks: if prior_peak is 0 or not found, use S_target directly. If S_target is None or ≤ 0, use month-mean fallback. For short-lag (h ≤ 4), retain parent's YoY ratio trend extrapolation (linear on raw ratio, as in the parent, to keep this direction independently testable). Ensure prediction is finite and nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-03-23", "2024-04-13", "2024-04-27"],
        "expected": "Prediction equals S_target (nearest value to 2023-11-16, approximately 3422) multiplied by a clipped intensity_ratio in [0.5, 2.0], where intensity_ratio = max(admissions in last 26 weeks of data) / max(admissions in the 26 weeks prior to that). Since the 2023-24 peak (5911) exceeds the 2022-23 peak, intensity_ratio > 1 and prediction > S_target."
      }
    }
  ]
}