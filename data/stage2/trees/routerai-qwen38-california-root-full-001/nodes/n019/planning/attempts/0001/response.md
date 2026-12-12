{
  "directions": [
    {
      "title": "Short-lag damped seasonal nudge",
      "hypothesis": "For short-lag origins (14-day gap), the last observation captures the current epidemic level but discards seasonal trajectory. A small nudge toward the prior-year same-week value (weight 0.2 on prior-year) should reduce MAE when the epidemic is in a ramp phase and the prior-year level is in the same directional band as the current trend, without the overshoot risk of a full seasonal-ratio.",
      "rationale": "In the short_lag fixed input, admissions ramp from 30 (Oct 5) to 142 (Nov 9) over five weeks, while the prior-year same-week window shows 231 (Nov 11) and 459 (Nov 25). Pure persistence at 142 ignores that the prior-year curve was already at 231–459 by mid-to-late November, suggesting the 2024 target week (Nov 23) is likely above 142. A 0.8/0.2 blend nudges upward conservatively.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: (1) Compute prior_target = target_end_date - 364 days. (2) Find all finite historical rows within 14 days of prior_target. If one or more exist, set py_val = mean of their admissions. (3) If py_val is available: prediction = 0.8 * last_val + 0.2 * py_val. (4) If no prior-year row within 14 days: prediction = last_val (fallback to pure persistence). If lag_days > 28: keep the parent's long-lag logic unchanged (0.5 * py_val + 0.5 * last_val with the same 21-day tolerance). Final safety: if prediction is not finite or negative, use median of finite admissions, else 0; clamp to max(0, prediction).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Branch: lag_days=14 ≤ 28, prior-year rows within 14d of 2023-11-18 exist (2023-11-11 and 2023-11-25 both 7d away), so py_val = (231+459)/2 = 345. Prediction = 0.8*142 + 0.2*345 = 182.4, which is strictly greater than last_val 142 and less than py_val 345."
      }
    },
    {
      "title": "Long-lag prior-year-weighted blend",
      "hypothesis": "For long-lag origins (161–203 day gap), the last released observation is from spring while the target falls in peak flu season (Nov). The prior-year same-week value is far more seasonally informative than a spring observation. Shifting the blend weight from 50/50 to 70/30 in favor of the prior-year value should reduce MAE on the seven long-lag origins by anchoring the forecast closer to the seasonally relevant level.",
      "rationale": "In the long_lag fixed input, the last observation is 151 (Apr 27, spring) and the prior-year target-week value is 360 (Nov 18, peak season). The parent's 50/50 blend gives 255.5, which is pulled well below the prior-year peak. Since the target week is in the same seasonal position as the prior-year value (mid-November), the prior-year value should carry more weight.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: keep the parent's short-lag logic unchanged (pure persistence: prediction = last_val). If lag_days > 28: (1) Compute prior_target = target_end_date - 364 days. (2) Find the closest finite historical row to prior_target. If its date distance is ≤ 21 days: py_val = its admissions. (3) If py_val is available: prediction = 0.7 * py_val + 0.3 * last_val. (4) If py_val is not available: prediction = last_val (fallback). Final safety: if prediction is not finite or negative, use median of finite admissions, else 0; clamp to max(0, prediction).",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "Branch: lag_days=203 > 28, prior-year row 2023-11-18 (360) is exactly at prior_target distance 0 ≤ 21, so py_val=360. Prediction = 0.7*360 + 0.3*151 = 297.3, which is strictly greater than the parent's 255.5 and strictly less than py_val 360."
      }
    }
  ]
}