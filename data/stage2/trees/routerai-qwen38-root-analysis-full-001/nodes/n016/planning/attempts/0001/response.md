{
  "directions": [
    {
      "title": "Single most-recent YoY ratio with wider clip",
      "hypothesis": "The single most recent year-over-year ratio is the strongest seasonal signal; averaging over 3 observations dilutes it. Reverting to the single-ratio mechanism with a wider clip [0.3, 3.0] should recover the n007-level MAE (~6252) while allowing the forecast to better capture extreme seasonal intensity without artificial truncation.",
      "rationale": "Ancestor n007 (single-observation seasonal ratio) achieved MAE 6252.46, while the parent n016 (mean of 3 ratios) achieved 6759.38. The 507-point degradation from smoothing indicates the most recent ratio carries the dominant signal and older ratios add noise rather than information at these lead times.",
      "implementation_instructions": "Read history.csv and task.json. Compute target_end_date. Find S_target as the nearest observation to (target_end_date - 364 days) within ±14 days, expanding to ±28 if needed. For short-lag (h ≤ 4 weeks): take the single most recent observation, compute its 52-week-prior reference (obs_date - 364 days) using the same nearest-value search, compute ratio = obs_value / ref_value, clip to [0.3, 3.0], and set prediction = S_target * ratio. For long-lag (h > 4 weeks): use S_target directly. Fallback hierarchy: if S_target not found within ±28 days, use mean of observations in target month ± 1 month; if that is empty, use overall mean. If ref_value for the last observation is not found or is zero, fall back to S_target. If S_target is zero or not found, use overall mean. Ensure prediction is finite and nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Uses only the 2024-11-09 observation (2516) with its 52-week-prior reference 2023-11-11 (2776), yielding ratio ≈ 0.906, clipped within [0.3, 3.0], and prediction = 4387 * 0.906 ≈ 3975."
      }
    },
    {
      "title": "YoY ratio trend extrapolation",
      "hypothesis": "During the autumn rise phase, the YoY ratio itself trends upward as the current season accelerates relative to last year. A static ratio (single or averaged) underestimates the target because it does not account for the ratio's own momentum. Fitting a linear trend to the last 4–6 available YoY ratios and projecting h weeks forward captures this acceleration, improving forecasts during the rise phase (October–November origins).",
      "rationale": "The parent uses a static ratio (mean of last 3) that assumes the current-year-to-last-year relationship is constant over the forecast horizon. In the short_lag case, recent admissions are rising sharply (287→261→548→1070→1440→2516 over 6 weeks), suggesting the ratio to last year is also increasing, so a static ratio at the last observation underestimates the target 2 weeks out.",
      "implementation_instructions": "Read history.csv and task.json. Compute target_end_date and h = (target_end_date - last_obs_date).days / 7.0. Find S_target as nearest observation to (target_end_date - 364 days) within ±14 days (expand to ±28). For short-lag (h ≤ 4): iterate over the last min(6, len(df)) observations in reverse. For each, compute its 52-week-prior reference (obs_date - 364 days) via nearest-value search (±14 days). If found and ref > 0, record (weeks_before_target, ratio) where weeks_before_target = (target_end_date - obs_date).days / 7.0. If at least 3 valid (t, ratio) pairs exist, fit OLS linear regression ratio = a + b*t using NumPy polyfit. Project ratio_target = a + b * h (h is weeks from last obs to target, so t_target = h relative to last obs; equivalently use t values measured as weeks before target and project to t=0). Clip ratio_target to [0.3, 3.0]. prediction = S_target * ratio_target. If fewer than 3 valid pairs, fall back to the single most recent ratio (clipped to [0.3, 3.0]). For long-lag (h > 4): use S_target directly. Fallbacks: if S_target not found, use month-based mean then overall mean. Ensure prediction is finite and nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "At least 3 valid YoY ratio pairs are available from recent observations (e.g., 2024-11-09/2023-11-11 ≈ 0.906, 2024-11-02 and 2024-10-26 with their respective references). A linear trend is fitted and projected 2 weeks forward to target_end_date 2024-11-23, yielding a ratio that reflects the upward trend in the rise phase, multiplied by S_target = 4387."
      }
    }
  ]
}