{
  "data_analysis": "Two clear regimes: (1) short_lag (28/35 origins, 14-day gap): recent data shows current seasonal state, e.g. short_lag shows rise 30→142 over 6 weeks (flu onset). (2) long_lag (7/35 origins, 161-203 day gap): last obs is ~Apr, target is ~Nov, so recent values (150-181) are irrelevant to the November target. Observed facts: strong annual seasonality (peak Nov-Jan, trough Jun-Sep); 2023-24 season peak (~1810) was ~43% below 2022-23 (~3159); within-season trend is monotonic (rising into peak, falling after). Hypotheses needing testing: (a) annual analogue is reliable despite inter-season amplitude variation; (b) short-term persistence captures the 2-week-ahead level when data is fresh; (c) a linear trend over 4 weeks extrapolates well during the rising phase. The long_lag regime forces reliance on calendar-aligned historical values since no recent signal is informative for the target month.",
  "directions": [
    {
      "title": "Seasonal Naive (Annual Analogue)",
      "hypothesis": "Primary signal: value at the same calendar week last year. Expected effect: captures seasonal position and amplitude. Best in long_lag where no recent data is seasonally relevant; also plausible in short_lag as a baseline.",
      "rationale": "In long_lag, recent_rows (Apr values 150-181) are useless for a Nov target, but calendar_rows shows 2023-11-18=360 which is the correct seasonal position. The 2023-24 season followed a similar shape to 2022-23, supporting year-over-year analogy.",
      "implementation_instructions": "1) Compute target_minus_1yr = target_end_date - 364 days. 2) Find the row in history whose date is closest to target_minus_1yr (within ±7 days). 3) Prediction = that row's admissions. 4) Fallback: if no row within ±14 days, take the mean of all rows whose date falls in the same ISO week ±1 of target_minus_1yr. 5) If still no match, use the overall median of the history. Calendar alignment: use exact date arithmetic (target_end_date minus 364 days), not row offsets. Minimum data: 1 row within the window. This model is the primary branch for long_lag origins.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18"],
        "expected": "target_end_date=2024-11-16; target-364d=2023-11-18; closest history row is 2023-11-18 with admissions=360. Prediction should equal 360. For short_lag (target 2024-11-23, minus 364d = 2023-11-25), prediction = 459."
      }
    },
    {
      "title": "Persistence (Recent Two-Week Mean)",
      "hypothesis": "Primary signal: the most recent observed level. Expected effect: tracks the current state of the series, capturing both seasonal level and any short-term shock. Best in short_lag where the last observation is only 2 weeks before the target.",
      "rationale": "In short_lag, the last two values are 89 (2024-11-02) and 142 (2024-11-09), both from the current rising phase. Their mean (115.5) is a reasonable 2-week-ahead estimate, far more relevant than the April values available in long_lag.",
      "implementation_instructions": "1) Take the last 2 rows of history.csv (by date). 2) Prediction = mean of their admissions values. 3) Fallback: if only 1 row exists, prediction = that row's value. 4) If 0 rows, prediction = 0. No calendar alignment needed beyond using the most recent rows. This model is the primary branch for short_lag origins. For long_lag origins, this model will produce a poor forecast (April-level ~150 vs November-level ~300-500), so it should be deprioritized or blended only when lag < 60 days.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02"],
        "expected": "Last two rows: 2024-11-09=142, 2024-11-02=89. Mean = (142+89)/2 = 115.5. Prediction should equal 115.5. This is a finite nonnegative value. For long_lag, last two rows are 2024-04-27=151 and 2024-04-20=154, mean=152.5, which is an inappropriate forecast for a November target."
      }
    },
    {
      "title": "Linear Trend Extrapolation (4-Week OLS)",
      "hypothesis": "Primary signal: the slope of the most recent 4 observations. Expected effect: captures the direction and rate of change (e.g., rising flu season), extrapolating 2 weeks forward. Best in short_lag during monotonic phases (rising into or falling from peak).",
      "rationale": "In short_lag, the last 4 values (70, 130, 89, 142) show a net upward trend. OLS over these 4 points gives a positive slope (~17.5/week), and extrapolating 2 weeks from the last point yields ~184, reflecting the accelerating flu season better than a flat persistence forecast.",
      "implementation_instructions": "1) Take the last 4 rows of history.csv. 2) Assign x = [0,1,2,3] (week indices from oldest to newest). 3) Fit y = a + b*x via OLS (numpy polyfit or manual). 4) Compute x_target = (target_end_date - last_obs_date).days / 7. 5) Prediction = max(0, a + b*(3 + x_target)). 6) Fallback: if fewer than 3 rows, use mean of available rows. If fewer than 1, use 0. 7) Clamp to nonnegative. Calendar alignment: x_target is computed from actual date difference, not row count. This model is useful in short_lag during trending phases. For long_lag, the April trend (flat/slightly declining) is meaningless for November, so this model is deprioritized when lag > 60 days.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "x=[0,1,2,3], y=[70,130,89,142]. OLS: slope b=17.5, intercept a=52.5. Last obs date=2024-11-09, target=2024-11-23, diff=14d, x_target=2. Prediction = 52.5 + 17.5*(3+2) = 52.5+87.5 = 140.0. Verify: finite, nonnegative, captures upward trend."
      }
    }
  ]
}