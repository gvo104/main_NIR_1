{
  "directions": [
    {
      "title": "Seasonal ratio scaling for short lag",
      "hypothesis": "When the target is within 28 days of the last observation and prior-year values exist near both the last-observation date and the target date, scaling the prior-year target value by the ratio of current to prior-year at the last-observation date captures seasonal momentum that pure persistence misses. Expected to reduce MAE on the 28 short-lag origins during building or declining seasons by incorporating the expected 2-week seasonal trajectory.",
      "rationale": "In the short_lag case, recent values show a clear upward trend (2, 79, 46, 63, 95, 182) while the prior-year value at the target period is 534, suggesting the season is still building and pure persistence of 182 likely under-predicts the 2-week-ahead target.",
      "implementation_instructions": "Read history.csv and task.json as before. Filter to date <= target_end_date. Compute target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 28: (1) Compute anchor_last = last_date - 365 days. Find the row in df whose date is closest to anchor_last within 7 days; call its value py_last. (2) Compute anchor_target = target_end_date - 365 days. Find the row in df whose date is closest to anchor_target within 7 days; call its value py_target. (3) If both py_last and py_target are found and py_last > 0: prediction = py_target * (last_value / py_last). (4) Fallback: if either prior-year observation is not found within 7 days, or py_last == 0, use prediction = last_value (persistence). If target_lag_days > 28: use the same long-lag logic as the parent (nearest prior-year within 7 days of target-365, else median of last 12, else median of all). Clip to nonnegative. All arithmetic uses float division. No learned model; purely calendar-based.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Seasonal ratio branch taken: py_last=427 (2023-11-11, 2 days from anchor 2023-11-09), py_target=534 (2023-11-25, 2 days from anchor 2023-11-23), forecast = 534*(182/427) ≈ 227.5"
      }
    },
    {
      "title": "Wider seasonal window with persistence fallback for long lag",
      "hypothesis": "Expanding the prior-year search window from 7 to 14 days will find valid seasonal matches for long-lag origins where the exact prior-year week is missing from the released history, and replacing the median-of-last-12 fallback with persistence (last value) avoids using data from a different season. Expected to reduce MAE on the 7 long-lag origins by eliminating the biased median fallback.",
      "rationale": "The parent's long-lag branch falls back to the median of the last 12 rows when no prior-year observation is within 7 days of target-365; these 12 rows can be from peak season (e.g., January-February values of 200-300+) while the target is in off-season (May-September, values near 0-50), producing a systematically high forecast.",
      "implementation_instructions": "Read history.csv and task.json as before. Filter to date <= target_end_date. Compute target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 28: prediction = last_value (persistence, unchanged from parent). If target_lag_days > 28: (1) Compute anchor = target_end_date - 365 days. (2) Find all rows in df whose date is within 14 days of anchor. (3) If at least one exists, select the one closest to anchor (tie-break: earlier date); prediction = that row's admissions value. (4) Fallback: if no row is within 14 days of anchor, prediction = last_value (persistence). Clip to nonnegative. No learned model; purely calendar-based.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18"],
        "expected": "Prior-year match found: anchor = 2023-11-16, observation 2023-11-18 is 2 days away (within 14-day window), forecast = 373"
      }
    }
  ]
}