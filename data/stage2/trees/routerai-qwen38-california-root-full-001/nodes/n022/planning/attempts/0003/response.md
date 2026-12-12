{
  "directions": [
    {
      "title": "Multi-year seasonal-ratio short-lag",
      "hypothesis": "For the 14-day-lag origins, a prior-year multiplier computed from one season can be noisy; using the median of all available prior-year multipliers for the same last-to-target window should reduce ratio variance and improve short-lag MAE when two or more historical multipliers exist.",
      "rationale": "28 of 35 validation origins have target_lag_days 14, so the parent's short-lag ratio dominates MAE, and the fixed short_lag case contains the 2023-11-11=231 and 2023-11-25=459 prior-year pair.",
      "implementation_instructions": "Read task.json and history.csv, filter dates <= issue_date, sort by date. If no rows, write 0. Let last_date and last_val be the final row, and gap = target_end_date - last_date. For gap > 28: candidate = target_end_date - 364 days; use the nearest released observation within 7 days, tie later; if none, use the median of rows within 28 days of candidate; if none, use the overall median; if none, use 0. For gap <= 28: for offsets y=1,2,... while last_date - 364*y >= first_date - 7 days, find the nearest observation within 7 days of last_date - 364*y and of target_end_date - 364*y, tie later. If both exist and the denominator value is > 0, store the finite positive ratio target_val / last_val. If no ratios are stored, predict last_val. Otherwise compute the median stored ratio; if 0.25 <= median_ratio <= 4.0, predict last_val * median_ratio, otherwise predict last_val. Ensure the final value is finite and nonnegative; replace nonfinite or negative values with 0 before writing the required prediction file.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short_lag enters the multi-year ratio branch and stores the 2023 ratio 459/231 approx 1.99; the output is finite nonnegative, and if that is the only stored ratio it equals 142*459/231 approx 282."
      }
    },
    {
      "title": "Multi-year seasonal median long-lag",
      "hypothesis": "For the 161-203-day lag origins, the parent's single previous-year nearest week can be noisy; taking the median of all released weeks in the same seasonal window across available years should give a more stable prior-year winter forecast and reduce long-lag MAE.",
      "rationale": "7 of 35 validation origins have long lags, and the fixed long_lag case provides 2023-11-18=360, within 2 days of target_py=2023-11-16, showing a usable prior-year seasonal anchor.",
      "implementation_instructions": "Read task.json and history.csv, filter dates <= issue_date, sort by date. If no rows, write 0. Let gap = target_end_date - last_date. For gap <= 28: use the parent short-lag logic: find nearest observations within 7 days of last_date - 364 days and target_end_date - 364 days, tie later; if both exist, the first denominator is > 0, and the ratio is within 0.2 to 5.0, predict last_val * ratio; otherwise predict last_val. For gap > 28: for offsets y=1,2,... while target_end_date - 364*y >= first_date - 7 days, collect all admissions whose dates are within 7 days of that candidate. If any values are collected, predict their median. If none are collected, fall back in order to the median within 28 days of target_end_date - 364 days, then the overall median, then 0. Ensure the final value is finite and nonnegative; replace nonfinite or negative values with 0 before writing the required prediction file.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18"
        ],
        "expected": "long_lag enters the multi-year seasonal-median branch and stores 2023-11-18=360 as an in-window value; the output is finite nonnegative and equals 360 if that is the only stored value."
      }
    }
  ]
}