{
  "directions": [
    {
      "title": "Restore last-observation short lag",
      "hypothesis": "At the 14-day short-lag origins, the most recent released week better captures the current admissions level than an equal 2-week mean, especially during rapid seasonal rises. Reverting the short-lag branch to the last observation should remove the 2-week-mean regression and recover ancestor-level MAE near 516.",
      "rationale": "The ancestor path shows n002 MAE 516.028 and n007 MAE 516.045 with last-observation short lag, while n016, which changed short lag to the mean of the last two rows, has MAE 604.274.",
      "implementation_instructions": "Implement a standalone program that reads ./input/history.csv and ./input/task.json, parses date, sorts by date, coerces admissions to float, drops nonfinite admissions, and keeps rows with date <= issue_date when issue_date is present. If no valid rows remain, write 0.0. Let last_date and last_admissions be the final valid row. Compute gap_days as target_end_date minus last_date in days. If gap_days <= 28, set forecast = last_admissions. If gap_days > 28, keep the parent long-lag logic: analogue_date = target_end_date - 364 days; select rows with abs(date - analogue_date) <= 14 days; if selected count > 0, forecast = mean of selected admissions, otherwise use median of the last 4 admissions if at least 4 rows exist, else last_admissions. Clip forecast to max(0, forecast); if nonfinite, use last_admissions or 0 if unavailable. Write a JSON object with key prediction and that finite nonnegative number to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09"],
        "expected": "gap_days is 14 from 2024-11-09 to 2024-11-23, so the short-lag branch is taken and prediction is 142 from the row 2024-11-09,admissions=142."
      }
    },
    {
      "title": "Last-observation short lag plus nearest prior-year long lag",
      "hypothesis": "For long-lag origins above 28 days, the single closest prior-year week is a cleaner seasonal level than averaging all rows in a plus-minus 14-day window. Using the nearest prior-year row should reduce long-lag MAE by avoiding dilution from adjacent off-peak weeks while preserving the seasonal fallback.",
      "rationale": "n007's multi-week seasonal long lag has MAE 516.045, slightly worse than n002's 516.028 despite the same short-lag mechanism, and the supplied long_lag case contains the exact prior-year analogue row 2023-11-18,admissions=360.",
      "implementation_instructions": "Implement a standalone program that reads ./input/history.csv and ./input/task.json, parses date, sorts by date, coerces admissions to float, drops nonfinite admissions, and keeps rows with date <= issue_date when issue_date is present. If no valid rows remain, write 0.0. Let last_date and last_admissions be the final valid row. Compute gap_days as target_end_date minus last_date in days. If gap_days <= 28, set forecast = last_admissions. If gap_days > 28, compute analogue_date = target_end_date - 364 days and select rows with abs(date - analogue_date) <= 14 days. If selected is nonempty, choose the selected row with minimum abs(date - analogue_date), breaking ties by earlier date, and set forecast to that row's admissions. If selected is empty, fall back to median of the last 4 admissions if at least 4 rows exist, else last_admissions, else 0. Clip forecast to max(0, forecast); if nonfinite, use last_admissions or 0 if unavailable. Write a JSON object with key prediction and that finite nonnegative number to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18"],
        "expected": "gap_days is 203 from 2024-04-27 to 2024-11-16, so the long-lag branch is taken; analogue_date is 2023-11-18 and the nearest selected row is 2023-11-18,admissions=360, so prediction is 360."
      }
    }
  ]
}