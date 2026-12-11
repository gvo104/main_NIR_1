{
  "directions": [
    {
      "title": "Short-lag mean-reversion blend",
      "hypothesis": "Weekly CA flu admissions exhibit slight mean-reversion at the 1-week horizon. Blending the last observation (weight 0.7) with the mean of the last 4 observations (weight 0.3) pulls extreme last-week values toward the recent level, reducing MAE versus pure persistence. Expected benefit is largest when the last observation deviates from the preceding 3-week average.",
      "rationale": "The parent (pure persistence, MAE 517.28) improved over n000 (mean of last 4, MAE 525.77), showing the process is close to a random walk but not perfectly so. n003 (OLS 3-week trend extrapolation, MAE 541.11) worsened performance, confirming that extrapolating away from the recent level is harmful. A convex combination between the two extremes captures the mild mean-reversion without over-extrapolating.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28 (short-lag branch): let last_val = admissions of the last row. Let recent_window = last min(4, n) admissions values. recent_mean = mean(recent_window). prediction = 0.7 * last_val + 0.3 * recent_mean. Fallback: if n == 1, prediction = last_val (no window to average). If n == 0, prediction = 0. If lag_days > 28 (long-lag branch): retain the parent's level-adjusted seasonal index logic unchanged (prior_target_date = target_end_date - 364d, find closest obs within 21d, compute ±182d window median, scale by current_median/py_median, fallback to py_target_val or current_median). Clamp prediction to [0, inf] and ensure finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Short-lag branch taken (lag_days=14<=28). last_val=142, recent 4 values=[70,130,89,142], recent_mean=107.75. prediction=0.7*142+0.3*107.75=131.73, which is strictly between 107.75 and 142."
      }
    },
    {
      "title": "Long-lag multi-week seasonal median",
      "hypothesis": "A single prior-year observation is a noisy estimate of the seasonal level at the target week. Replacing it with the median of all prior-year observations within ±21 days of the prior target date reduces variance in the seasonal anchor, improving long-lag MAE. Expected benefit is on the 7 long-lag origins where a single prior-year week may be an outlier within the seasonal window.",
      "rationale": "The parent's long-lag branch selects the single closest prior-year observation and scales it by a median ratio. In the long_lag fixed case, the prior target is 2023-11-16 and the closest observation is 2023-11-18 (360 admissions). The history spans 2022-10-01 to 2024-04-27, so roughly 8 weekly observations fall within ±21 days of 2023-11-16. Using their median as the seasonal anchor is more robust to a single anomalous week while preserving the same level-scaling mechanism.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days. If lag_days > 28 (long-lag branch): prior_target_date = target_end_date - 364d. Define window [prior_target_date - 21d, prior_target_date + 21d]. Select all history observations with dates in this window. If count >= 2: py_anchor = median of those observations. If count == 1: py_anchor = that single value. If count == 0: fallback to current_median (median of all history admissions). Then compute the ±182d window around prior_target_date as in the parent for py_median. If py_anchor > 0 and py_median > 0 and window_len >= 4: prediction = py_anchor * (current_median / py_median). Else: prediction = py_anchor. Fallback if py_anchor is 0 or unavailable: prediction = current_median. If lag_days <= 28: retain parent's pure persistence (last observation value). Clamp to [0, inf], ensure finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"],
        "expected": "Long-lag branch taken (lag_days=203>28). prior_target_date=2023-11-16. The ±21d window [2023-10-26, 2023-12-07] contains multiple weekly observations including 2023-11-18 (360). py_anchor = median of all obs in that window (>=2 obs), which differs from the parent's single-value 360. Prediction = py_anchor * (current_median/py_median), a finite nonnegative value."
      }
    }
  ]
}