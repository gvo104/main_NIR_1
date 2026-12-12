{
  "directions": [
    {
      "title": "Short-lag persistence branch",
      "hypothesis": "When the latest released observation is 21 days or less before target_end_date, the current level is a stronger short-horizon signal than the previous-year same week. Replacing the 52-week analogue with the latest value for the 28 fourteen-day-lag origins should lower MAE, while keeping the analogue for longer gaps preserves the long-lag seasonal signal.",
      "rationale": "Fixed short_lag shows latest 2024-11-09=142, while the parent's 52-week analogue date 2023-11-25 has supplied value 459; parent MAE 896.86 is worse than persistence MAE 525.77, so short-lag recent values are being discarded.",
      "implementation_instructions": "1) Read task and history; parse date, admissions, and issue_date as timestamps; sort by date, keep date <= issue_date, replace NaN admissions with 0, clip to 0. 2) If no rows remain, write a JSON object with key prediction equal to 0. 3) latest_date = max(date); lag_days = (target_end_date - latest_date).days. 4) If lag_days <= 21, forecast = admissions at latest_date. 5) Else compute analogue_date = target_end_date - 364 days; if at least one row is within 7 days of analogue_date, use the row with smallest absolute day difference, ties by earlier date; else use median of rows in target_end_date.month of target_end_date.year - 1; if that is empty, use overall median. 6) Ensure finite and nonnegative and write the JSON prediction. No randomness; deterministic.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "With target_lag_days=14 <= 21, the short branch is taken and the forecast is the latest value 142 from 2024-11-09, not 459 from 2023-11-25."
      }
    },
    {
      "title": "Prior-season window median",
      "hypothesis": "The single closest week 52 weeks before target_end_date is a noisy seasonal point. Using the median of all released rows within 14 calendar days of target_end_date - 364 days should reduce large single-week errors when several prior-year weeks bracket the target, while the fallback chain preserves the parent behavior when the window is empty.",
      "rationale": "Fixed long_lag target 2024-11-16 gives the 52-week analogue date 2023-11-18, and the supplied 2023-11-18=360 row is inside the 14-day window; the parent uses only the closest single week and discards any additional bracketing prior-season rows.",
      "implementation_instructions": "1) Read task and history; parse date, admissions, and issue_date as timestamps; sort by date, keep date <= issue_date, replace NaN admissions with 0, clip to 0. 2) If no rows, write prediction 0. 3) anchor = target_end_date - 364 days; window = rows with abs(date - anchor).days <= 14. 4) If window is nonempty, forecast = median(window admissions). 5) Else anchor2 = target_end_date - 728 days; if rows within 14 days of anchor2 exist, use their median. 6) Else use median of rows in target_end_date.month of target_end_date.year - 1; if empty, use overall median. 7) Ensure finite and nonnegative and write the JSON prediction. No randomness.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "The seasonal window branch is taken: 2023-11-18 is exactly 364 days before 2024-11-16 and is included in the median, rather than using off-season 2024-04-27=151."
      }
    }
  ]
}