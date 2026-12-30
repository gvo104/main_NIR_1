{
  "directions": [
    {
      "title": "Robust seasonal median for long-lag",
      "hypothesis": "A single seasonal point is noisy; taking the median of all history rows within ±21 days of (target_end_date - 364d) reduces variance in the long-lag forecast. Expected benefit: lower MAE on the 7 long-lag origins where the parent's single-point seasonal fallback adds ~44 extra error per origin versus pure persistence.",
      "rationale": "The pure persistence baseline (n000, MAE 407.74) outperforms the parent (n020, MAE 416.54) by 8.8 MAE, and since both use identical logic for the 28 short-lag origins, the entire difference comes from the 7 long-lag origins where the parent's single-point seasonal fallback is harmful. A robust window median reduces sensitivity to one outlier week.",
      "implementation_instructions": "Read history.csv and task.json. Parse dates, sort. Compute lag_days = (target_end_date - last_date).days. If lag_days <= 28: prediction = last_val (unchanged). If lag_days > 28: compute seasonal_date = target_end_date - 364 days. Find all rows where |row.date - seasonal_date| <= 21 days. If count >= 1: prediction = median of those rows' admissions. Else expand to ±35 days. If still none: prediction = last_val. Ensure finite and nonnegative; else 0. Required inputs: history.csv, task.json. Fallback: if history is empty, write 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Enters long-lag branch (lag=203>28); seasonal_date=2023-11-17; row 2023-11-18 (652) is within ±21d; prediction = median of all rows in that window (will be >=1 value, includes 652)."
      }
    },
    {
      "title": "YoY intensity ratio for long-lag",
      "hypothesis": "The current season's spring level relative to last year's spring captures a year-to-year intensity multiplier. Scaling the robust seasonal median by this ratio (capped to [0.5, 2.0]) adjusts for seasons that are stronger or weaker than last year. Expected benefit: if this year's flu is ~2x last year's (266 vs 137 in spring), the November forecast should reflect that, reducing systematic under- or over-prediction on long-lag origins.",
      "rationale": "In the long_lag fixed input, 2024-04-27 has 266 admissions while 2023-04-29 has only 137, a ~2x ratio. The parent ignores this signal entirely and uses the raw 652 from 2023-11-18. If the intensity shift persists into November, the true value is likely higher than 652, and a ratio-adjusted forecast would be closer.",
      "implementation_instructions": "Read history.csv and task.json. Parse dates, sort. Compute lag_days. If lag_days <= 28: prediction = last_val. If lag_days > 28: (1) Compute seasonal_date = target_end_date - 364d. Find rows within ±21d of seasonal_date; seasonal_median = their median (fallback: expand to ±35d, else last_val). (2) Compute ratio: take last 4 rows of history; for each, find the closest row to (that_date - 364d) within ±14d. Compute mean of last 4 values and mean of matched last-year values. ratio = mean_current / mean_lastyear. Cap ratio to [0.5, 2.0]. (3) prediction = capped_ratio * seasonal_median. Fallback: if no matched last-year rows or mean_lastyear <= 0, set ratio = 1.0 (use seasonal_median alone). Ensure finite and nonnegative; else 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Enters long-lag branch; last 4 weeks include 2024-04-27 (266); matched last-year includes 2023-04-29 (137); ratio > 1 (capped at 2.0); prediction = capped_ratio * seasonal_median, which exceeds 652."
      }
    }
  ]
}