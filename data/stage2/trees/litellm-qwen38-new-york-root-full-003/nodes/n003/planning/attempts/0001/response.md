{
  "directions": [
    {
      "title": "Recency-weighted level for short lag",
      "hypothesis": "For origins where the last observation is within 21 days of the target (28 of 35 origins), the current level is the dominant predictor. The sinusoid ignores recent values entirely, producing forecasts based on a smoothed annual curve that can be far from the actual current level. A recency-weighted average of the last 4 weeks will track the current epidemic state and should substantially reduce MAE on these origins.",
      "rationale": "In the short_lag fixed input, the last 6 weeks show values 7, 0, 5, 7, 15, 55 — a recent uptick from near-zero baseline. The sinusoid fitted over 111 rows spanning two flu seasons would produce a value based on the averaged annual curve at day-of-year 327, which is unlikely to match the current level of ~55. The persistence baseline (MAE 370) already outperforms the sinusoid (MAE 647), confirming that recent level is a stronger signal than the fitted seasonal shape for short-lag origins.",
      "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 21: take the last min(4, n) observations. Assign weights [1.0, 0.7, 0.5, 0.3] from most recent to oldest (pad with 0 if fewer than 4). Compute weighted average = sum(w_i * y_i) / sum(w_i). 4. If gap_days > 21: fall back to empirical seasonal analogue (find row closest to target_end_date - 365 days within ±21 days; if none found, use the parent's sinusoid). 5. Clip prediction to max(0, pred). 6. Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback: if n < 2, predict 0. If gap > 21 and no seasonal match found, use parent's sinusoid logic.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Prediction should be in range [15, 55], reflecting the recent low-to-moderate level (last 3 values: 55, 15, 7), rather than the sinusoid's fitted annual curve value at day-of-year 327."
      }
    },
    {
      "title": "Empirical seasonal analogue (same week last year)",
      "hypothesis": "For long-lag origins (7 of 35, gaps 161-203 days), the target falls in peak flu season while the last observation is in late spring. A fitted sinusoid averages amplitude over all years in the training window, but flu season intensity varies dramatically year-to-year. The actual observed value from the same calendar week in the previous year captures the real seasonal amplitude and is a more accurate seasonal reference than a parametric fit.",
      "rationale": "In the long_lag fixed input, the target is 2024-11-16 and the calendar row for 2023-11-18 shows 123 admissions. The sinusoid fitted over 83 rows (Oct 2022 - Apr 2024) would produce a smoothed estimate at day-of-year 320 that reflects the average of the 2022-2023 and 2023-2024 November peaks, not the specific 2023-2024 season's amplitude. The empirical analogue uses the actual 123 from 2023-11-18, which is the true seasonal reference for that week.",
      "implementation_instructions": "1. Read history.csv and task.json. 2. Compute target_last_year = target_end_date - pd.Timedelta(days=365). 3. For each row in history, compute abs_days = |row_date - target_last_year|.days. 4. Find the row with minimum abs_days. If min abs_days <= 21, use that row's admissions value as the prediction. 5. If no row within 21 days of target_last_year exists (e.g., data gap), fall back to the parent's sinusoid method (two harmonics if n>=100, one harmonic if n>=52, nearest annual analogue if n<52). 6. Clip to max(0, pred). 7. Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback: if history is empty, predict 0. If no seasonal match within 21 days, use sinusoid.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "Prediction should equal 123 (the admissions value at 2023-11-18, which is 2 days from the 365-day-prior target date 2023-11-16), not the sinusoid's smoothed annual curve value."
      }
    }
  ]
}