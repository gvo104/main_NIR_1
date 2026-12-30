{
  "directions": [
    {
      "title": "Lag-aware recent-season median for 14-day lag origins",
      "hypothesis": "For the 28 origins whose latest released observation is 14 days before target_end_date, current-season admissions carry the most recent level and should often beat a static prior-year week. Using the median of the last three released values gives a stable short-horizon estimate; long-lag origins fall back to the seasonal analogue. Expected effect: lower MAE on short-lag origins and fewer repeated predictions.",
      "rationale": "The released validation facts show 28 of 35 origins have a 14-day lag, while the parent code predicts from target_end_date - 364 days regardless of that gap. The fixed short_lag case contains recent 2024-11-09 value 182 versus 52-week 2023-11-25 value 534, showing recent current-season information is discarded.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep rows with date <= issue_date and sort by date. If empty, prediction=0. Let last_date be max date. If (target_end_date - last_date).days <= 14, take the last min(3, len(df)) rows and set prediction to their median; if fewer than 3, use the available values. Else compute d0=target_end_date-364 days; if exact row exists use its admissions. Else find prev row date<d0 and next row date>d0 within 7 days; if both exist and the day denominator is nonzero, linearly interpolate; if denominator is zero, use the mean of rows at that date; if only one side exists, use that row; if none within 7 days, use mean of last min(4,len(df)). Clamp to finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Short-lag branch triggers because 2024-11-23 is 14 days after 2024-11-09; prediction is median(63, 95, 182) = 95.0."
      }
    },
    {
      "title": "Interpolated 52-week analogue for missing seasonal weeks",
      "hypothesis": "The parent's nearest-within-7-days fallback can assign the same observed week to adjacent target dates when a 7-day gap surrounds the 52-week analogue date, producing repeated predictions. Linearly interpolating between the released weeks immediately before and after d0 preserves the successful seasonal mechanism while making missing-date estimates date-specific.",
      "rationale": "The planning diagnostic for ancestor n002 is repeated_predictions, the released history has a largest calendar gap of 7 days, and the parent source uses a single nearest row when the exact 52-week date is absent.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep rows with date <= issue_date and sort by date. If empty, prediction=0. Compute d0=target_end_date-364 days. If a row has date == d0, prediction=that admissions. Else find prev row date<d0 and next row date>d0, both within 7 days of d0. If both exist and (next_date - prev_date).days > 0, prediction=prev_val+(next_val-prev_val)*(d0-prev_date).days/(next_date-prev_date).days. If denominator is zero, use the mean of admissions at that date. If only one side exists, use that row. If none within 7 days, use mean of last min(4,len(df)). Clamp to finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "Exact 52-week branch triggers because 2024-11-16 minus 364 days is 2023-11-18; prediction is 373.0, not the recent 2024-04-27 value 150."
      }
    }
  ]
}