{
  "directions": [
    {
      "title": "Multi-week ratio averaging for short-lag",
      "hypothesis": "Averaging the year-over-year ratio over the last 3 weeks instead of using only the last week's ratio reduces noise in the scaling factor, particularly when individual weekly counts are low (e.g., 2, 1, 5 in early October). This should reduce MAE on the 28 short-lag origins by producing a more stable estimate of seasonal intensity drift.",
      "rationale": "The parent uses a single-point ratio (34/54 ≈ 0.63 for the short_lag case). The recent rows show high variance in early-season values (2, 1, 5, 12) before the upswing to 27, 34. A 3-week average ratio smooths this noise while still capturing the seasonal trend, and the last 3 weeks (12, 27, 34) are all in the same upswing phase, making their ratios more mutually consistent.",
      "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute target_lag = (target_end_date - last_obs_date).days. 3. If target_lag <= 56: (a) Find A = closest history value to (target_end_date - 365 days) within 42 days. (b) For each of the last 3 observations (dates d1, d2, d3), find its analogue (di - 365 days, closest within 42 days) with value Bi. (c) Compute ratios ri = value_i / Bi for each i where Bi > 0. (d) If at least 2 valid ratios exist, ratio = mean(valid ratios), clamped to [0.2, 5.0]. Prediction = A * ratio. (e) If fewer than 2 valid ratios, fall back to parent's single-week logic. 4. If target_lag > 56: prediction = A (same as parent). 5. Fallback: if A is None, use last_obs_value. 6. Clamp to max(0, prediction); ensure finite. Required inputs: history.csv, task.json. No new dependencies.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Prediction equals A * mean(r1, r2, r3) where A is closest to 2023-11-23 (value 102 at 2023-11-25), r1=12/analogue(2023-10-26), r2=27/analogue(2023-11-02), r3=34/analogue(2023-11-09≈2023-11-11=54). Result is positive, finite, and differs from parent's 102*(34/54)≈64.2."
      }
    },
    {
      "title": "Season-peak ratio scaling for long-lag origins",
      "hypothesis": "For the 7 long-lag origins (target 5-7 months ahead), the raw last-year analogue ignores whether the current flu season is stronger or weaker than last year's. Scaling the analogue by the ratio of the current season's peak to last year's peak at the same calendar window captures this season-level intensity shift, which the parent's point-level ratio cannot access when the last observation is in a different season.",
      "rationale": "In the long_lag case, the last observation (2024-04-27, value 86) is from the 2023-24 season peak period, while the target (2024-11-16) is in the next season. The parent falls back to the raw analogue (72 at 2023-11-18) with no correction. But the 2023-24 season peaked at 216 (2024-03-23), and if the 2022-23 season peak was lower, the November 2024 values are likely higher than the November 2023 analogue suggests.",
      "implementation_instructions": "1. Read history.csv and task.json. 2. Compute target_lag. 3. Find A = closest history value to (target_end_date - 365) within 42 days. If A is None, fall back to last_obs_value. 4. If target_lag <= 56: use parent's logic (single-week ratio). 5. If target_lag > 56: (a) Identify the current season window: the most recent contiguous block of observations where the season is active (use the last 26 weeks of history as a proxy). (b) Find current_peak = max admissions in this window. (c) Find the same calendar window shifted back 365 days in history; find prior_peak = max admissions in that window. (d) If prior_peak > 0: season_ratio = current_peak / prior_peak, clamped to [0.3, 3.0]. Prediction = A * season_ratio. (e) If prior_peak == 0 or window not found: prediction = A (raw analogue fallback). 6. Clamp to max(0, prediction); ensure finite. Required inputs: history.csv, task.json. No new dependencies.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-03-23", "2023-11-18"],
        "expected": "Branch: target_lag=203 > 56, season-peak scaling applied. A=72 (2023-11-18). current_peak=216 (2024-03-23). prior_peak = max admissions in the 2022-23 season's same calendar window (found in history). Prediction = 72 * clamp(216/prior_peak, 0.3, 3.0). Result is positive, finite, and differs from raw analogue 72."
      }
    }
  ]
}