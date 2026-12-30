{
  "directions": [
    {
      "title": "2-week smoothed current level for short-gap ratio",
      "hypothesis": "The last single observation can be a noisy spike (e.g., 347 following 101 in the short_lag case). Replacing it with a 2-week mean reduces variance in the ratio multiplier, yielding a more stable prediction when the most recent week is an outlier relative to the preceding week.",
      "rationale": "In the short_lag fixed input, the last two observations are 101 (2024-11-02) and 347 (2024-11-09), a 3.4x jump. The parent uses only 347 as the current level, amplifying this spike through the ratio 347*(701/462)≈527. A 2-week mean of 224 gives ratio 224*(701/462)≈340, a more moderate estimate.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. In the short-gap branch (gap<=28), compute smoothed_level = mean of the last min(2, len(df)) admissions values instead of last_obs_value. 3. Compute A and B as before (target_analogue_date and lastobs_analogue_date, ±7 days). 4. If A and B found and B>0: ratio_pred = smoothed_level * (A/B); prediction = 0.7*ratio_pred + 0.3*A. 5. Fallbacks unchanged from parent (if B missing/zero: 0.5*A+0.5*smoothed_level; if A missing: smoothed_level). 6. Long-gap branch unchanged. 7. Clamp nonnegative, write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "smoothed_level=(101+347)/2=224; ratio_pred=224*(701/462)≈340.3; prediction=0.7*340.3+0.3*701≈448.5, which is lower than the parent's ≈579."
      }
    },
    {
      "title": "Multi-year seasonal average for long-gap origins",
      "hypothesis": "For long-gap origins (gap>28), the last observation is from a different season (e.g., April spring vs November fall target). Blending it with the annual analogue injects out-of-season noise. A multi-year average of the same calendar position across all available years is a more robust seasonal estimate and should reduce error on the 7 long-gap origins.",
      "rationale": "The long_lag fixed input has 83 rows spanning 2022-10-01 to 2024-04-27, covering two November seasons. The parent blends 0.5*652 (2023-11-18) + 0.5*266 (2024-04-27, April) = 459. A multi-year average of November values (2022 and 2023) would use only in-season data.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. In the long-gap branch (gap>28): compute target_analogue_date = target_end_date - 364 days. 3. Collect all rows within ±7 days of target_analogue_date - 364k days for k=0,1,2,... (i.e., same calendar position in each available year). 4. If 2+ values found: prediction = mean of those values. 5. If exactly 1 value found: prediction = 0.7*A + 0.3*last_obs_value (heavier analogue weight than parent's 0.5/0.5). 6. If 0 values found: prediction = last_obs_value. 7. Short-gap branch unchanged from parent. 8. Clamp nonnegative, write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "Target analogue = 2023-11-18 (652). Prior year = 2022-11-20±7d should exist in the 83-row history. If found, prediction = mean(652, value_2022). If only one year available, prediction = 0.7*652 + 0.3*266 = 536.2."
      }
    }
  ]
}