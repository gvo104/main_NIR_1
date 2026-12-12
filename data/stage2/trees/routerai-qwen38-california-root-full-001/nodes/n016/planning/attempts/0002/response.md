{
  "directions": [
    {
      "title": "Revert short-lag to linear OLS trend",
      "hypothesis": "Log-linear transformation over-extrapolates during moderate weekly growth typical of CA flu onset; linear OLS on raw admissions produces less aggressive predictions that better match actual week-over-week increments, reducing MAE on the 28 short-lag origins.",
      "rationale": "Ancestor n007 (linear trend + persistence blend) scored MAE 479.84 while n016 (log-linear, the parent) scored 498.84, a 19-point regression from the log transformation.",
      "implementation_instructions": "Read task.json and history.csv as in parent. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28: take last min(6, n) rows; if any y <= 0 or n < 3, fall back to last_value. Fit y = a + b*x via np.polyfit where x is day-offset from first window date. If b > 0: pred_trend = a + b * x_target (clamped >= 0); compute R2 of the linear fit (ss_res/ss_tot, fallback R2=1 if ss_tot < 1e-12); w = 0.3 + 0.4 * clamp(R2, 0, 1); prediction = w * pred_trend + (1-w) * last_value. If b <= 0: prediction = last_value. If polyfit fails or non-finite: prediction = last_value. If lag_days > 28: unchanged from parent (nearest prior-year observation within 7 days of target_end_date - 364d, else median). Clamp to [0, inf]. Fallback: any exception yields last_value (or 0 if n==0).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-09"],
        "expected": "Linear slope on last 6 weeks (30,30,70,130,89,142) is positive; branch 'slope>0' taken; prediction > last_value 142 and < log-linear equivalent (which would be higher due to exp extrapolation)."
      }
    },
    {
      "title": "Damped seasonal-ratio adjustment for long-lag",
      "hypothesis": "When the current season's level at the last observed calendar point differs from the prior year's level at the same point by a moderate factor (0.5–2.0x), scaling the prior-year target-week value by that ratio corrects for inter-season intensity differences, reducing error on the 7 long-lag origins.",
      "rationale": "In the long_lag case, last observation 2024-04-27=151 while prior-year same-point 2023-04-29=26 (ratio 5.8, extreme); the prior-year target 2023-11-18=360 is used directly. A damped ratio gated to [0.5, 2.0] would leave this case unchanged but adjust cases where seasons track at different but comparable intensities.",
      "implementation_instructions": "Read task.json and history.csv. Compute lag_days. If lag_days > 28: (1) Find prior_year_target = target_end_date - 364d. Locate nearest observation to prior_year_target within 7 days; if none, use median as base_pred. (2) Find last_obs_date and last_obs_value. Locate nearest observation to (last_obs_date - 364d) within 14 days; if found and its value > 0, compute ratio = last_obs_value / prior_same_point_value. (3) If 0.5 <= ratio <= 2.0: prediction = base_pred * ratio. Else: prediction = base_pred. (4) If no prior_same_point found or its value <= 0: prediction = base_pred (no adjustment). If lag_days <= 28: use linear OLS trend blended with persistence (same as direction 1). Clamp to [0, inf]. Fallback: any missing prerequisite (zero denominator, no observation in window) yields base_pred unchanged.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Ratio = 151/26 = 5.8 exceeds upper bound 2.0; damped-ratio branch NOT taken; prediction equals base_pred = 360 (prior-year same-week value at 2023-11-18)."
      }
    }
  ]
}