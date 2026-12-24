{
  "directions": [
    {
      "title": "Short-lag prior-year growth ratio",
      "hypothesis": "At 14-day lags, prior-year growth between the latest released week and the 52-week target is a released seasonal signal that the parent's latest-value persistence discards. Applying that capped growth rate to the current latest value should reduce under-forecasting during seasonal ramps and lower MAE on the 28 short-lag origins.",
      "rationale": "The supplied short_lag case releases 2024-11-09=2516, 2023-11-11=2776, and 2023-11-25=4387, giving a prior-year 14-day growth factor of about 1.58 that the parent's naive short-lag branch ignores.",
      "implementation_instructions": "Read task.json and history.csv; parse dates; keep rows with date <= issue_date and finite admissions. If empty, write 0. Compute latest_date and latest_val. target_lag_days=(target_end_date-latest_date).days. For target_lag_days<=105: find seasonal_target at target_end_date-52 weeks and prior_latest at latest_date-52 weeks, using exact date or nearest within 7 days. If both exist and prior_latest>0, ratio=seasonal_target/prior_latest, cap ratio to [0.5,2.0], prediction=latest_val*ratio. If prior_latest is missing or zero, or seasonal_target is missing, fall back to latest_val. For target_lag_days>105, retain the parent long branch: find seasonal_val at target_end_date-52 weeks (exact or nearest 7 days), else median in [target-56w,target-48w], else latest; prediction=0.7*seasonal_val+0.3*latest_val if seasonal_val exists else latest_val. No learned parameters are used, so all inputs are released history. Clip to >=0, replace nonfinite values with latest_val or 0 if no data, and write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "target_lag_days=14 takes the short branch; the prior ratio 4387/2776 is inside the cap, so prediction=2516*4387/2776, about 3976.1, finite and nonnegative."
      }
    },
    {
      "title": "Long-lag near-window seasonal median",
      "hypothesis": "For 161-203-day lags, a single 52-week target week can be noisy. Replacing it with the median of released weeks within seven days of the prior-year target phase preserves the parent's seasonal-anchor plus latest blend while reducing anchor variance, expected to improve the 7 long-lag origins without changing short-lag behavior.",
      "rationale": "The parent already improved by using a 52-week seasonal anchor in the long branch, and the long_lag case releases the prior-year anchor 2023-11-18=3422 plus surrounding history, so a local median around that phase is supported by released data.",
      "implementation_instructions": "Read task.json and history.csv; parse dates; keep rows with date <= issue_date and finite admissions. If empty, write 0. Compute latest_date and latest_val. target_lag_days=(target_end_date-latest_date).days. For target_lag_days>105: anchor_date=target_end_date-52 weeks; near_window rows with abs(date-anchor_date)<=7 days. If near_window nonempty, seasonal_val=median(near_window admissions). Else use median in [target-56w,target-48w]. If that is also empty, seasonal_val=None. If seasonal_val is finite, prediction=0.7*seasonal_val+0.3*latest_val; otherwise prediction=latest_val. For target_lag_days<=105, retain the parent short branch prediction=latest_val. No learned parameters are used. Clip to >=0, replace nonfinite values with latest_val or 0 if no data, and write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "target_lag_days=203 takes the long branch; the 7-day anchor window around 2023-11-18 is nonempty and contains 3422, latest is 2337, so prediction is finite nonnegative as 0.7*median(window)+0.3*2337."
      }
    }
  ]
}