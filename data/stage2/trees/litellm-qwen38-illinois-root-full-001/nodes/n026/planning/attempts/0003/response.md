{
  "directions": [
    {
      "title": "Short-lag seasonal trend-persistence blend",
      "hypothesis": "Illinois weekly flu admissions have a strong annual component. On the 28 origins with 14-day lead time, the current 4-week trend and last value capture recent momentum but can miss the seasonal magnitude. Adding the prior-year same-week value with a bounded weight should reduce MAE when the recent ramp is below the prior-year level, while fallbacks keep behavior close to the parent when no prior-year anchor exists.",
      "rationale": "The parent short-lag branch uses only the last four observations and persistence. The short_lag case shows rising recent admissions ending 2024-11-09=34 and also contains a prior-year same-week row 2023-11-25=102, an available seasonal signal currently discarded.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date, keep only rows with date <= issue_date, sort by date. No learned model is used. If empty, write 0. Let last_date be the final row and lag_days=(target_end_date-last_date).days. If lag_days <= 28 and at least two rows: take the last min(4,len) rows, fit a degree-1 polynomial with x=0..n-1 and y=admissions, set x_target=(target_end_date-first_window_date).days/7, and trend=max(0, predicted). persistence=last admissions. seasonal: anchor=target_end_date-364 days; choose the closest admissions within 7 days, else closest within 14 days, else median of prior-year rows in the target month, else median of all rows. If seasonal is found, forecast=0.40*trend + 0.30*persistence + 0.30*seasonal; if seasonal is missing, forecast=0.5*trend + 0.5*persistence. If lag_days <= 28 and one row, use that row. If lag_days > 28, use the parent long-lag logic unchanged. If any value is NaN or Inf, fall back to 0.5*trend + 0.5*persistence when available, otherwise 0. Clamp final to >=0 and write prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "lag_days=14 selects short-lag; recent row 2024-11-09=34 provides persistence, and anchor 2023-11-25 finds supplied row 2023-11-25=102 within 7 days, so the seasonal term is active in the weighted forecast and output is finite nonnegative."
      }
    },
    {
      "title": "Long-lag prior-year local annual median",
      "hypothesis": "For origins 161-203 days after the last observation, the target is in the following flu season and the strongest available signal is the prior-year same calendar week. A single week can be noisy; using the median of prior-year weeks within 14 days of target-364 days should reduce week-to-week variance and lower MAE on the seven long-lag origins while preserving the seasonal date.",
      "rationale": "The parent long-lag branch already uses annual recurrence, and the long_lag case has a 203-day gap from last observation 2024-04-27 to target 2024-11-16 with a prior-year exact row 2023-11-18=72, showing the branch relies on one annual observation.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date, keep only rows with date <= issue_date, sort by date. No learned model is used. If empty, write 0. Let last_date be final row and lag_days=(target_end_date-last_date).days. If lag_days > 28: anchor=target_end_date-364 days; local=rows with abs((date-anchor).days) <= 14. If local is nonempty, forecast=median of local admissions; if only one row, use that value. If local is empty, use the parent fallback: median of prior-year rows in target month, then median of all rows, then 0. If lag_days <= 28, use the parent short-lag logic unchanged. If forecast is NaN or Inf, fall back to median of all rows, then 0. Clamp final to >=0 and write prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "lag_days=203 selects long-lag; last observation 2024-04-27 gives the gap, and anchor 2023-11-18 includes supplied row 2023-11-18=72, so the local prior-year set is nonempty and output is finite nonnegative."
      }
    }
  ]
}