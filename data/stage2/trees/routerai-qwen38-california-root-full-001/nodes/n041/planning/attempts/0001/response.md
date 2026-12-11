{
  "directions": [
    {
      "title": "Short-lag two-week smoothed persistence",
      "hypothesis": "Averaging the last two observations reduces single-week noise in the short-lag branch. Since 28 of 35 origins are short-lag, even a small per-origin MAE reduction dominates the overall score. Expected effect: lower MAE on short-lag origins where week-to-week variability is high but the underlying level is stable.",
      "rationale": "The short_lag case shows recent values 89, 142 with large week-over-week swings (30→70→130→89→142). Pure persistence (142) captures the latest level but is sensitive to one noisy week. A two-week average (115.5) smooths this while retaining responsiveness, unlike the 3-week OLS slope (n003, MAE 541) or seasonal ratio (n008, MAE 589) which overfit or mis-scale.",
      "implementation_instructions": "Read task.json and history.csv as in parent. Sort by date, filter finite admissions. If n==0, write 0. Compute lag_days = (target_end_date - last_date).days. If lag_days <= 28: if n >= 2, prediction = 0.5 * last_val + 0.5 * second_last_val; else prediction = last_val. If lag_days > 28: keep parent logic (0.7*py_val + 0.3*last_val with 21-day proximity check, fallback to last_val). Final safety: clamp to max(0, prediction); if not finite, use median of finite admissions or 0. Required inputs: ./input/task.json, ./input/history.csv. Fallback: if fewer than 2 finite rows, use the single available value.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "Short-lag branch taken (lag_days=14<=28); prediction equals 0.5*(89+142)=115.5"
      }
    },
    {
      "title": "Long-lag prior-year-only with severity ratio damp",
      "hypothesis": "For long-lag origins (161-203 day gap), the spring observation has minimal predictive power for November flu admissions. A damped severity-ratio approach—scaling the prior-year target by the geometric mean of (last_val/py_last) and 1—anchors the forecast to the seasonal peak while gently adjusting for year-to-year epidemic intensity. Expected effect: lower MAE on the 7 long-lag origins by reducing over-reliance on a seasonally irrelevant spring value.",
      "rationale": "The long_lag case shows last_val=151 (April) vs py_target=360 (Nov 18) and py_last=26 (Apr 29 prior year). The raw ratio 151/26=5.8 is extreme, but a damped version (geometric mean with 1) gives sqrt(5.8)≈2.4, yielding forecast≈360*0.5*(1+2.4)≈612, which is more moderate than the parent's 0.7*360+0.3*151=315 while still reflecting a potentially more severe season.",
      "implementation_instructions": "Read task.json and history.csv as in parent. Sort, filter finite. If n==0, write 0. Compute lag_days. If lag_days <= 28: prediction = last_val (unchanged). If lag_days > 28: prior_date = target_end_date - 364d. Find closest row to prior_date within 21d → py_target. Also find closest row to (last_obs_date - 364d) within 21d → py_last. If py_target is available: if py_last is available and py_last > 0: ratio = last_val / py_last; damped_ratio = sqrt(ratio) (geometric mean of ratio and 1); prediction = py_target * 0.5 * (1 + damped_ratio). Else (py_last missing or 0): prediction = py_target. If py_target not available: prediction = last_val. Fallback for zero denominators: if py_last is 0 or missing, skip the ratio and use py_target directly. Final safety: clamp to max(0, prediction); if not finite, use median or 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Long-lag branch (lag_days=203>28); py_target=360 (2023-11-18), py_last=26 (2023-04-29), ratio=151/26, damped_ratio=sqrt(151/26)≈2.41, prediction=360*0.5*(1+2.41)≈614"
      }
    }
  ]
}