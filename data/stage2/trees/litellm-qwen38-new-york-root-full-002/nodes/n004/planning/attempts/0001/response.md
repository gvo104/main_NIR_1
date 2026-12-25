{
  "directions": [
    {
      "title": "Mean of last two observations for short-lag",
      "hypothesis": "Averaging the last two weekly admissions values reduces single-week noise in the 14-day-lag branch while retaining responsiveness to the current epidemic level. Expected to reduce MAE on the 28 short-lag origins by smoothing out week-to-week variability when the most recent observation is an outlier relative to the prior week.",
      "rationale": "In the short_lag fixed input, the last observation (2024-11-09: 55) is 3.7× the prior week (2024-11-02: 15), a large week-over-week jump that may reflect noise or a sharp onset. The parent uses only the last value (55); a two-week mean (35) provides a more stable estimate of the current level without introducing a lag beyond one week.",
      "implementation_instructions": "Read ./input/task.json for target_end_date and ./input/history.csv. Sort by date. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 60: if len(df) >= 2, forecast = mean of the last two admissions values; else forecast = the single value. If lag_days > 60: use the parent's annual-analogue fallback hierarchy unchanged (closest within ±14d of target-364d, then ±28d, then same-month-prev-year median, same-month-any-year median, overall median). Ensure forecast is finite and nonnegative. Write to ./working/prediction.json. Fallback for empty history: forecast = 0.0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02"],
        "expected": "Forecast equals (55 + 15) / 2 = 35.0, which is less than the parent's persistence value of 55 and greater than the prior-week value of 15."
      }
    },
    {
      "title": "Window mean around annual analogue for long-lag",
      "hypothesis": "Averaging all observations within ±14 days of the annual-analogue date (target_end_date − 364d) reduces variance in the seasonal reference compared to selecting a single closest point. Expected to improve the 7 long-lag origins by providing a more robust seasonal baseline when multiple weeks of data are available near the reference date.",
      "rationale": "The parent's long-lag branch picks the single closest observation to (target_end_date − 364d). In the long_lag fixed input, the analogue date is 2023-11-18 with admissions 123. If neighboring weeks (e.g., 2023-11-11 or 2023-11-25) also exist in history, averaging them reduces the impact of any single-week anomaly in the seasonal reference.",
      "implementation_instructions": "Read ./input/task.json for target_end_date and ./input/history.csv. Sort by date. Compute lag_days. If lag_days <= 60: forecast = last observed value (persistence, same as parent). If lag_days > 60: compute analogue_date = target_end_date − 364 days. Select all rows with dates in [analogue_date − 14 days, analogue_date + 14 days]. If any exist, forecast = mean of their admissions. If none, fall back to: (1) closest within ±28 days of analogue_date, (2) median of same calendar month in prev year, (3) median of same calendar month any year, (4) median of all observations. Ensure forecast is finite and nonnegative. Write to ./working/prediction.json. Fallback for empty history: forecast = 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "The long-lag branch is taken (lag = 203 > 60). The analogue date is 2023-11-18. Forecast equals the mean of all admissions with dates in [2023-11-04, 2023-12-02]; if 2023-11-18 (123) is the only row in that window, forecast = 123.0."
      }
    }
  ]
}