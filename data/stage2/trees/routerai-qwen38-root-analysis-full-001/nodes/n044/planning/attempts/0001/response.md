{
  "directions": [
    {
      "title": "Seasonal ratio with level scaling for short-lag",
      "hypothesis": "The weekly seasonal shape is stable across years but the level varies. For short-lag origins, anchoring to the prior-year target value and scaling by the recent-to-prior-year ratio captures year-to-year intensity changes while preserving the seasonal level, reducing error when momentum over- or under-shoots the expected seasonal value.",
      "rationale": "In the short_lag case, recent rows show a rapid autumn rise (287→2516 over 6 weeks) while calendar_rows show the prior-year target-week value (2023-11-25: 4387). The parent's momentum predicts ~3054, but the prior-year anchor at 4387 scaled by the recent ratio (~0.91) gives ~3975, closer to the expected seasonal level during the peak build-up phase.",
      "implementation_instructions": "1. Read task.json and history.csv. Parse dates and admissions. Filter to date <= min(issue_date, target_end_date), finite values, sort by date. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 120 (short-lag): (a) Find the observation in history closest to (target_end_date - 364 days) within a 14-day window; call it prior_target. (b) For the last up-to-4 observations, find each one's prior-year counterpart (date - 364d within 14 days). Compute the ratio current/prior for each pair where prior > 0. (c) If at least one valid ratio exists, scale_factor = mean(valid ratios); pred = prior_target * scale_factor. (d) Fallback: if no prior_target found or no valid ratios, use parent's momentum: last + 0.5*(last - prev). 4. If lag_days > 120: use parent's seasonal-naive (nearest to target-364d within 14 days, else last_val). 5. Clamp to >= 0, ensure finite, write round(pred, 2).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "Prior-year target found at 2023-11-25 (4387); at least one valid ratio computed (e.g., 2516/2776); prediction is positive and differs from pure momentum (3054) by entering the seasonal-ratio branch."
      }
    },
    {
      "title": "Multi-week linear trend with horizon-aware damping",
      "hypothesis": "The parent's 2-point momentum (last + 0.5*(last-prev)) is sensitive to single-week noise and uses a fixed damping that does not account for the actual 2-week forecast horizon. A linear regression on the last 4-6 observations extrapolated to the target date with per-step damping provides a more robust trend estimate, reducing variance from noisy individual weeks while preserving directional signal during seasonal transitions.",
      "rationale": "In the short_lag case, the last 6 values (287, 261, 548, 1070, 1440, 2516) show a clear upward trend but with irregular step sizes (-26, +287, +522, +370, +1076). A 2-point momentum uses only the last noisy step (+1076), while a 6-point regression averages the trend, giving a more stable slope for the 2-week extrapolation.",
      "implementation_instructions": "1. Read task.json and history.csv. Parse dates and admissions. Filter to date <= min(issue_date, target_end_date), finite values, sort by date. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 120 (short-lag): (a) Take the last min(6, n) observations. (b) Assign x = 0, 1, 2, ... to these observations (weekly index). (c) Fit OLS linear regression y = a + b*x using numpy.polyfit or manual least squares. (d) Compute x_target = (target_end_date - date_of_first_selected_obs).days / 7. (e) pred = a + b * x_target. (f) Apply damping: if b > 0, multiply b by 0.8 (dampen upward extrapolation); if b < 0, multiply b by 0.9 (dampen downward less aggressively since admissions floor at 0). Recompute pred = a + b_damped * x_target. (g) Fallback: if n < 3, use parent's momentum (last + 0.5*(last-prev) or last if n==1). 4. If lag_days > 120: use parent's seasonal-naive (nearest to target-364d within 14 days, else last_val). 5. Clamp to >= 0, ensure finite, write round(pred, 2).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "With n>=3, enters the regression branch. The 6-point slope is positive (upward trend), x_target ≈ 2.0 (two weeks after last obs), and the damped prediction is positive and finite, differing from the parent's 2-point momentum value of 3054."
      }
    }
  ]
}