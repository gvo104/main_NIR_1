{
  "directions": [
    {
      "title": "Damped recent trend for short lag; unscaled 364-day analogue for long lag",
      "hypothesis": "For lag <=60 days, the latest released week and its positive week-over-week change are more predictive than an 8-week EWMA; using last + 0.5*positive change captures seasonal onset while damping noise. For lag >60 days, the closest observation to target_end_date - 364 days directly estimates the target week's seasonal level. Expected to lower MAE in the 28 short-lag origins and avoid peak-ratio distortion in the 7 delayed origins.",
      "rationale": "short_lag recent_rows show 2024-11-02 admissions 15 rising to 2024-11-09 admissions 55, which the parent EWMA would damp; parent MAE 698.32 is worse than persistence 370.46 and annual analogue 532.71, indicating smoothing and peak scaling may hurt.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, keep rows with date <= issue_date, sort by date. If no rows, prediction=0. Let last_date and last_val be the final row, and lag_days=(target_end_date-last_date).days. If lag_days<=60: if at least 2 rows, prediction=last_val+0.5*max(0.0,last_val-prev_val); if one row, prediction=that value; if none, 0. If lag_days>60: anchor=target_end_date-364 days; choose the closest row within 28 days of anchor and use its admissions. If none, use median admissions in target_end_date.month in target_end_date.year-1; if none, median of all admissions; if none, 0. No division is used, so no zero-denominator case; replace nonfinite values by 0 and clamp to >=0. Write ./working/prediction.json as {\"prediction\": value}.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "lag=14 uses the short branch and returns 75, calculated from 2024-11-09=55 and 2024-11-02=15 as 55+0.5*(55-15)."
      }
    },
    {
      "title": "Latest-value short lag; unscaled 364-day analogue for long lag",
      "hypothesis": "For lag <=60 days, the most recent released week is the most stable short-horizon predictor and avoids EWMA lag. For lag >60 days, the same-calendar-week previous-year value aligned by target_end_date - 364 days is the appropriate seasonal estimate without inter-season peak scaling. Expected to reduce parent error by restoring a persistence-style short-lag estimate and a plain seasonal estimate for delayed origins.",
      "rationale": "long_lag calendar_rows include 2023-11-18 admissions 123, exactly 364 days before target 2024-11-16; parent peak ratio can modify this value, and ancestor annual MAE 532.71 is better than parent 698.32 while persistence MAE 370.46 supports latest-value short lag.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, keep rows with date <= issue_date, sort by date. If no rows, prediction=0. Let last_date and last_val be the final row, and lag_days=(target_end_date-last_date).days. If lag_days<=60: prediction=last_val. If lag_days>60: anchor=target_end_date-364 days; choose the closest row within 14 days of anchor, otherwise within 28 days, and use its admissions. If no analogue, use median admissions in target_end_date.month in target_end_date.year-1; if none, median of all admissions; if none, 0. No division is used, so no zero-denominator case; replace nonfinite values by 0 and clamp to >=0. Write ./working/prediction.json as {\"prediction\": value}.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18"],
        "expected": "lag=203 uses the long branch and returns 123, the admissions value on the 364-day analogue date 2023-11-18, without peak scaling."
      }
    }
  ]
}