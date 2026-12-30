{
  "directions": [
    {
      "title": "Single-week ratio with low-count guard",
      "hypothesis": "The most recent YoY ratio best captures current seasonal intensity. The parent's 3-week equal-weight averaging dilutes this signal during rapid seasonal transitions (ramping up or down), pulling the estimate toward earlier, less representative ratios. Using only the most recent ratio (with a 2-week fallback when the observation is below 10 to guard against noise at low counts) should recover n014-level accuracy (MAE ~261) while adding robustness for very low-count weeks.",
      "rationale": "n014 (single-week ratio) achieved MAE 261.26 while its child n030 (3-week average ratio) regressed to 316.26. In the short_lag case, the last 3 observations (12, 27, 34) are in a steep upswing; earlier weeks have lower ratios that bias the 3-week mean downward, causing underprediction of the target which is further along in the upswing.",
      "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute analogue_date = target_end_date - 365 days. Find A = closest history row to analogue_date within 42 days. 3. If A is None: prediction = last_obs_value. 4. Compute target_lag = (target_end_date - last_obs_date).days. 5. If target_lag <= 56: (a) If last_obs_value >= 10: find B = closest row to (last_obs_date - 365) within 42 days; if B > 0, ratio = last_obs_value / B clamped to [0.2, 5.0]; prediction = A * ratio; else prediction = A. (b) If last_obs_value < 10: compute ratios for last 2 observations (each vs its own analogue within 42 days); if >= 1 valid ratio (denom > 0), prediction = A * mean(valid_ratios) clamped to [0, inf]; else prediction = A. 6. If target_lag > 56: prediction = A. 7. Clamp prediction to max(0, pred); ensure finite. 8. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02"],
        "expected": "last_obs_value=34 >= 10, so single-week ratio path is taken. Prediction = A * (34 / B3) where B3 is the analogue of 2024-11-09 (closest to 2023-11-09, which is 2023-11-11 with value 54). Expected prediction approximately 102*(34/54) ≈ 64, distinct from the parent's 3-week averaged result."
      }
    },
    {
      "title": "Local trend base with single-week ratio",
      "hypothesis": "The closest single point to the target's analogue date may misrepresent the true value at that exact date when last year's season was changing rapidly. Fitting a local OLS linear trend to last year's observations within ±14 days of the analogue date and evaluating at the exact analogue date yields a more accurate base. Combined with the single-week YoY ratio, this uses the shape (not just a point) of last year's trajectory, which should improve accuracy on both short-lag and long-lag origins.",
      "rationale": "In the short_lag case, last year's values around the target's analogue date (2023-11-23) show a steep rise: 54 on 2023-11-11 and 102 on 2023-11-25. The closest point (2023-11-25, value 102) overestimates the value at 2023-11-23. A linear trend through these points gives approximately 95 at Nov 23, a more accurate base for the ratio adjustment.",
      "implementation_instructions": "1. Read task.json and history.csv. 2. analogue_date = target_end_date - 365 days. 3. Select all history rows with |date - analogue_date| <= 14 days. 4. If >= 2 such rows: fit OLS linear regression (x = days from analogue_date, y = admissions); A_trend = predicted value at x=0. If < 2 such rows: find closest row within 42 days of analogue_date; A_trend = that row's value. 5. If A_trend is None (no row within 42 days): prediction = last_obs_value. 6. Compute target_lag = (target_end_date - last_obs_date).days. 7. If target_lag <= 56: find B = closest row to (last_obs_date - 365) within 42 days; if B > 0, ratio = last_obs_value / B clamped to [0.2, 5.0]; prediction = A_trend * ratio; else prediction = A_trend. 8. If target_lag > 56: prediction = A_trend. 9. Clamp to max(0, pred); ensure finite. 10. Write to ./working/prediction.json. Fallback for zero-denominator: if B is None or B <= 0, use A_trend directly.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-11", "2023-11-25"],
        "expected": "Two points within ±14 days of analogue_date (2023-11-23): 2023-11-11 (54) at x=-12 and 2023-11-25 (102) at x=+2. OLS slope ≈ (102-54)/(2-(-12)) = 3.43/week; intercept at x=0 ≈ 54 + 3.43*12 ≈ 95. Prediction = 95 * (34/54) ≈ 60, distinct from the parent's A=102 base."
      }
    }
  ]
}