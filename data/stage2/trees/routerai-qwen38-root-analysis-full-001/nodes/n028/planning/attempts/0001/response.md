{
  "directions": [
    {
      "title": "Short-lag seasonal momentum adjustment",
      "hypothesis": "For target_lag_days <= 14, the prior-year change from the week matching the last observation to the target week captures seasonal acceleration or decay that a local 6-week linear fit can miss, especially when recent slope is flat or negative. Adding that seasonal delta to the last value should lower MAE on the 28 short-lag origins and reduce repeated last-value predictions when the prior-year delta is nonzero.",
      "rationale": "In the fixed short_lag case, the parent short-lag branch uses only the last six weeks, but the released prior-year rows show 2023-11-11=2776 and 2023-11-25=4387, a +1611 seasonal ramp available at forecast time while last is 2024-11-09=2516.",
      "implementation_instructions": "Read task.json and history.csv; sort history by date. Let last_date, last_val, target_end, and target_lag_days = (target_end - last_date).days. If target_lag_days <= 14: compute d_t = target_end - 364 days and d_l = last_date - 364 days. Find the nearest history rows to d_t and d_l. If both are within 7 days and finite, set seasonal_delta = val_t - val_l and prediction = max(0, last_val + seasonal_delta). If either prior-year date is missing or farther than 7 days, fall back to the parent short-lag branch: linear trend on the last min(6, n_rows) rows, using the last value if the fitted slope is negative or if n_rows < 4. If history is empty, write 0.0. Use no learned training; all operations are deterministic nearest-date lookups and final clipping to a finite nonnegative number.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "target_lag=14, prior-year delta=4387-2776=1611, so the seasonal branch predicts max(0, 2516+1611)=4127."
      }
    },
    {
      "title": "Long-lag level-shift adjusted annual analogue",
      "hypothesis": "For target_lag_days > 14, the unscaled prior-year target can be biased when the current season's latest available level is far from the prior-year same latest week. Averaging the unscaled analogue with a fully level-shifted analogue should improve the 7 long-lag origins when current and prior-year levels differ, while staying close to the parent when they agree and reducing repeated fixed analogue forecasts.",
      "rationale": "In the fixed long_lag case, the parent uses 2023-11-18=3422 alone, but released rows also show 2024-04-27=2337 versus 2023-04-29=909, a +1428 current-season level difference that is available before target and is discarded by the parent.",
      "implementation_instructions": "Read task.json and history.csv; sort history by date. Let last_date, last_val, and target_lag_days = (target_end - last_date).days. If target_lag_days > 14: compute d_t = target_end - 364 days and find A_t as the nearest history row within 7 days. If n_rows == 0, write 0.0; if n_rows < 4, use the last value; if n_rows < 55 or A_t is missing or farther than 7 days, fall back to the parent long-lag logic using the median of all admissions. If A_t is available, compute d_l = last_date - 364 days and A_l as the nearest history row within 7 days. If A_l is available and last_val is finite, set full_shift = last_val + (A_t - A_l) and prediction = max(0, 0.5 * A_t + 0.5 * full_shift), equivalently A_t + 0.5 * (last_val - A_l). If A_l is missing or farther than 7 days, prediction = A_t. No ratios are used, so there are no zero denominators; if any value is nonfinite, use the nearest parent fallback.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "A_t=3422, A_l=909, last=2337; the adjusted branch predicts 3422 + 0.5*(2337-909) = 4136."
      }
    }
  ]
}