{
  "directions": [
    {
      "title": "Multi-week annual analogue for long-lag origins",
      "hypothesis": "A single annual analogue point is noisy; averaging the 3 nearest weekly observations to target_end_date - 364 days reduces variance in long-lag predictions (7 of 35 origins) without introducing bias, since adjacent weeks in the same seasonal phase are highly correlated.",
      "rationale": "The parent's long-lag branch selects exactly one row (closest to target_end_date - 364 days). In the long_lag case, that row is 2023-11-18 with value 3422, but adjacent weeks 2023-11-11 (2776) and 2023-11-25 (4387) bracket it, showing the single point sits in a rising segment where a 3-week mean (≈3528) better represents the seasonal level.",
      "implementation_instructions": "Steps: (1) Read history.csv and task.json as before. (2) Compute w = (target_end_date - last_obs_date).days / 7.0. (3) If w > 4 (long-lag branch): compute analogue_date = target_end_date - 364 days. Find the index of the row closest to analogue_date. Take up to 2 adjacent rows (one before, one after) in the sorted history, yielding a window of 1-3 rows. prediction = mean of admissions in that window, clipped to >= 0. Fallback: if n == 1, use that value; if n == 0, prediction = 0.0. (4) If w <= 4 and n >= 2: keep the parent's damped trend unchanged. (5) Write prediction.json. Required inputs: history.csv, task.json. No new dependencies.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18"],
        "expected": "Prediction is the mean of admissions at 2023-11-18 and its adjacent weekly neighbors in history (≈3528 if 2023-11-11 and 2023-11-25 are present), differing from the parent's single-point 3422."
      }
    },
    {
      "title": "Seasonal-ratio blend for short-lag origins",
      "hypothesis": "During seasonal onset the damped trend under-predicts because it cannot capture the convex acceleration of the flu curve. A seasonal-ratio component (last_value / last_year_same_week × last_year_target_week) encodes the expected seasonal shape from the prior year; blending it with the damped trend at 50/50 reduces MAE during onset and peak-transition weeks.",
      "rationale": "In the short_lag case, the damped trend gives ≈2842 while the seasonal ratio (2516/2776 × 4387 ≈ 3976) captures the rapid rise seen in the 2023-24 season at the same calendar position. The 50/50 blend (≈3409) sits between them and is robust to year-to-year amplitude differences that would make either extreme wrong.",
      "implementation_instructions": "Steps: (1) Read history.csv and task.json. (2) Compute w. (3) If w <= 4 and n >= 2: (a) Compute damped_trend as in parent (OLS on last min(6,n), phi=0.5, damped_sum). (b) Compute seasonal_ratio: find row closest to (last_obs_date - 364 days) → val_ref; find row closest to (target_end_date - 364 days) → val_target. If both exist and val_ref > 0: sr = (last_value / val_ref) * val_target. Else sr = damped_trend (fallback). (c) prediction = 0.5 * damped_trend + 0.5 * sr, clipped to >= 0. (4) If w > 4: keep parent's single annual analogue. (5) If n == 1: use that value. If n == 0: 0.0. Required inputs: history.csv, task.json. Fallback for missing analogue rows: use damped_trend alone.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-11", "2023-11-25", "2024-11-09"],
        "expected": "Seasonal ratio = (2516/2776)*4387 ≈ 3976; damped trend ≈ 2842; blended prediction ≈ 3409, strictly between the two component values."
      }
    }
  ]
}