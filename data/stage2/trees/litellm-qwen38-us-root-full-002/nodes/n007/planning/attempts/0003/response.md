{
  "directions": [
    {
      "title": "Recency-weighted YoY ratio for short lags",
      "hypothesis": "For the 28 lag-14 origins, the current season's amplitude is better estimated by several recent current/prior-year ratios than by the last observation alone; a recency-weighted ratio applied to the target analogue should lower ratio noise and MAE when the season's level shifts week-to-week.",
      "rationale": "The parent source computes ratio only from df.iloc[-1] and its prior-year counterpart, while short_lag's recent rows show a strong ramp (287 to 2516) and supplied prior-year rows 2023-11-11=2776 and target analogue 2023-11-25=4387, indicating multiple usable YoY pairs near the target.",
      "implementation_instructions": "Implement a standalone program that reads ./input/task.json and ./input/history.csv, parses dates, sorts by date, and uses only rows with date <= last observed date. Compute target_end_date, last_date, lag_days=(target_end_date-last_date).days. Compute analogue_value with the parent fallback chain: exact target_end_date-364d, then closest within 7d, then median of previous-year rows in target month±1 month, then median of last 52 rows, else 0. If lag_days <= 28: take up to the 8 most recent historical rows whose dates are within 56 days of last_date. For each row date d, prior_date=d-364d; look up prior value exact or within 7d. If prior value is finite and >0, add ratio=admissions/prior_value with weight exp(-0.5*floor((last_date-d)/7)). If weighted denominator >0, weighted_ratio=sum(w*r)/sum(w); else fall back to the parent single last-observation ratio if its prior value is >0, otherwise analogue_value. prediction=analogue_value*weighted_ratio. If lag_days > 28, prediction=analogue_value. Replace NaN/inf with 0, clamp to 0, and write ./working/prediction.json as {\"prediction\": number}.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "lag=(2024-11-23-2024-11-09)=14, so the short-lag branch runs; the ratio set includes 2024-11-09=2516 compared with 2023-11-11=2776, and the target analogue is the 2023-11-25 value 4387; prediction is finite nonnegative."
      }
    },
    {
      "title": "Long-lag multi-year seasonal anchor",
      "hypothesis": "For the 7 origins with lag 161-203, there is no recent target-season data and a single 52-week analogue can be noisy; weighting the same calendar-week value across the prior 2-3 years, with the nearest year dominant, should reduce variance and improve MAE when the nearest season is atypical.",
      "rationale": "long_lag's fixed rows show last_date 2024-04-27, target_end_date 2024-11-16, target_lag_days 203, and a single supplied target anchor 2023-11-18=3422, so the parent uses only the nearest prior-year week while earlier years in the 83-row history remain unused.",
      "implementation_instructions": "Implement a standalone program with the same input/output interface. Read task.json and history.csv, parse dates, sort. Compute lag_days from last observed date to target_end_date. For lag_days <= 28, preserve the parent short-lag logic: compute analogue_value with the parent fallback chain and scale by the last observation's prior-year ratio when that prior value is finite and >0, otherwise use analogue_value. For lag_days > 28: for k=1,2,3 compute anchor_date=target_end_date-364*k days and find an admission value by exact match or within 7 days. For each found finite nonnegative value, use weight 0.6**(k-1). If total weight >0, prediction=sum(w*value)/sum(w); otherwise fall back to the parent analogue_value chain (target-364d exact/±7d, previous-year target month±1 month median, last-52 median, else 0). Replace NaN/inf with 0, clamp to 0, and write ./working/prediction.json as {\"prediction\": number}. The method is deterministic and uses only calendar date offsets, not row offsets.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "last date 2024-04-27 gives lag=(2024-11-16-2024-04-27)=203>28, so the long-lag branch runs; 2023-11-18=3422 is the nearest seasonal anchor with the largest weight, and if no earlier-year anchors are found the output is exactly 3422."
      }
    }
  ]
}