{
  "directions": [
    {
      "title": "Nearest prior-year weekly anchor",
      "hypothesis": "Florida influenza admissions repeat by calendar week, so the nearest prior-year admission count to target_end_date is a stronger seasonal signal than the last released value. This should reduce MAE by making the forecast depend on the target calendar, especially for the seven 161-203-day-lag origins where the last observation is months stale.",
      "rationale": "In the supplied long_lag case, the target 2024-11-16 has a stale last observation 2024-04-27=266, while the prior-year week 2023-11-18=652 is directly aligned to the target and is currently discarded by the parent.",
      "implementation_instructions": "Write a single deterministic Python program. Read ./input/history.csv and ./input/task.json. Parse dates, sort by date, coerce admissions to float, and drop nonfinite rows. If no usable row remains, write 0. Let target = task target_end_date. Let candidate = target - 365 days. Find the history date minimizing abs(date - candidate); break ties by earlier date. If no prior-year date is available, fallback to the last admissions value, or 0 if history is empty. Otherwise prediction = admissions at the nearest prior-year date. Clip to nonnegative, enforce finiteness, and write {\"prediction\": number} to ./working/prediction.json. Use no network, randomness, or training; runtime is trivial.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2023-11-25",
          "2024-11-09"
        ],
        "expected": "Nearest prior-year date to target 2024-11-23 is 2023-11-25 with admissions 701, so the forecast equals 701."
      }
    },
    {
      "title": "Lag-regime hybrid: persistence short, seasonal long",
      "hypothesis": "The 28 validation origins have a 14-day lag, supporting persistence from the last observation; the 7 origins with 161-203-day lag violate that assumption and cause repeated stale forecasts. Switching to a prior-year anchor only when the latest observation is more than 28 days before target should preserve short-lag accuracy while reducing repeated-prediction error on long lags.",
      "rationale": "The fixed long_lag case has target_lag_days 203 from 2024-04-27=266 to 2024-11-16, and its prior-year calendar row 2023-11-18=652 is available, so a lag-aware branch can replace the parent's repeated 266 forecast on such origins.",
      "implementation_instructions": "Use the same I/O and validation as the parent. Read history.csv and task.json, sort by date, and retain finite nonnegative admissions. If history is empty, write 0. Compute last_date and last_value from the most recent row. Compute lag_days = (target_end_date - last_date).days; if negative or missing, use last_value. If lag_days <= 28, prediction = last_value. If lag_days > 28, find the nearest history date to target_end_date - 365 days; if a row is found within 28 days, use its admissions, otherwise fallback to last_value. Clip to nonnegative, ensure finite, and write prediction.json. Deterministic O(n) implementation.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "lag_days=203 triggers the seasonal branch; nearest prior-year date to 2024-11-16 is 2023-11-18 with 652, so the forecast equals 652 rather than the stale 266."
      }
    }
  ]
}