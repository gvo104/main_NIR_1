{
  "directions": [
    {
      "title": "Short-lag persistence with seasonal fallback",
      "hypothesis": "For the 28 released origins with a 14-day lag from the latest released observation to target_end_date, the latest weekly admissions is the most direct available predictor; using it for short lags and falling back to a previous-year same-date level only for long lags should lower MAE compared with scaling a previous-year window by a current-season ratio.",
      "rationale": "Released validation origins include 28 at 14-day lag, and ancestor n000 persistence has MAE 407.74, below n003 437.50 and parent n009 742.49. The parent uses the last observation only inside a ratio and does not return it directly, discarding a strong short-horizon level signal while the path MAE worsened.",
      "implementation_instructions": "1) Read ./input/history.csv with columns date and admissions, parse date as datetime, and sort by date. If no rows are available, write prediction 0. 2) Read target_end_date from ./input/task.json. 3) Let last_date be the maximum date and last_val be the float admissions value of that row. 4) Compute lag_days = (target_end_date - last_date).days. 5) If lag_days <= 28, set prediction = last_val. 6) Otherwise compute seasonal_date = target_end_date - 364 days, choose the row with minimum abs(date - seasonal_date), breaking ties by earliest date; if that minimum gap is <= 35 days, set prediction to the float admissions value of that row, otherwise set prediction = last_val. 7) If prediction is not finite or is negative, replace it with 0. 8) Create ./working if needed and write exactly {\"prediction\": prediction}. No division is used, so no zero-denominator handling is required beyond the missing-seasonal fallback.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "With target_end_date 2024-11-23 and last released row 2024-11-09=347, lag_days=14, so the short-lag branch is taken and prediction is exactly 347."
      }
    },
    {
      "title": "Shrunk additive offset for long lags",
      "hypothesis": "For long lags, a previous-year same-date level plus a halved absolute offset from the latest released week to its previous-year counterpart should capture current-season intensity more safely than multiplicative ratio scaling; short lags use the latest observation. Expected effect is lower long-lag MAE by avoiding over-scaling of a prior-year seasonal anchor.",
      "rationale": "In the fixed long_lag case, 2024-04-27=266 and 2023-04-29=137 show a +129 absolute current-season deviation, while 2023-11-18=652 is the previous-year November anchor. The parent would scale the November anchor by a multiplicative ratio derived from April, whereas a shrunk additive offset uses the same information more conservatively.",
      "implementation_instructions": "1) Read and sort ./input/history.csv; if empty, write prediction 0. 2) Read target_end_date from ./input/task.json. 3) Let last_date be the maximum date and last_val its admissions float. 4) Compute lag_days = (target_end_date - last_date).days. 5) If lag_days <= 28, set prediction = last_val. 6) Otherwise compute seasonal_date = target_end_date - 364 days and find the closest row within 35 days, breaking ties by earliest date; set T to that row's admissions float, or T = last_val if no such row exists. 7) Compute offset_date = last_date - 364 days and find the closest row within 35 days; if found, D = last_val - counterpart float admissions, otherwise D = 0. 8) Shrink D to 0.5 * D and cap D to +/- 0.75 * max(T, last_val, 1.0). 9) Set prediction = T + D. 10) If prediction is not finite or negative, replace it with 0. 11) Create ./working if needed and write exactly {\"prediction\": prediction}. No division is used; missing seasonal or counterpart rows have explicit fallbacks.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "Under the stated closest-row rule, seasonal anchor T=2023-11-18=652; latest offset uses 2024-04-27=266 minus 2023-04-29=137, so D=129, halved D=64.5, and prediction is 716.5."
      }
    }
  ]
}