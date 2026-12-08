{
  "directions": [
    {
      "title": "Damped prior-year 2-week transition for short lags",
      "hypothesis": "For target_lag_days <= 14, the last observed value captures current state but discards the seasonal transition that occurred over the same 2-week interval in the previous year. Scale the last value by a damped prior-year growth factor g = value at target_end_date-364 days / value at last_observed_date-364 days, using forecast = last_value * (1 + 0.5 * (g - 1)). This should reduce under- or over-prediction during onset and decline weeks while damping limits week-to-week noise. Expected benefit is mainly on the 28 short-lag origins when prior-year same-date points are available and g is away from 1; otherwise it falls back to persistence.",
      "rationale": "The supplied short_lag case shows a strong recent ramp: 2024-11-09 admissions are 2516, and the same interval last year moves from 2023-11-11=2776 to 2023-11-25=4387, information that pure persistence ignores. The ancestor path also shows local 4-week trend extrapolation worsened MAE, supporting a smoother prior-year transition factor rather than a raw local slope.",
      "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date, and ./input/history.csv with columns date, admissions. Parse dates, sort by date, and if issue_date is present keep only rows with date <= issue_date. If 0 rows remain, write 0.0. If 1 row remains, write that admissions value. Compute last_date and target_lag_days = (target_end_date - last_date).days. For target_lag_days <= 14, set last_value to the admissions value at last_date. Compute prior_target_date = target_end_date - 364 days and prior_last_date = last_date - 364 days. Find the history date closest to each prior date; break ties by the earlier date. Let a be the admissions value at the closest prior_last_date and b the admissions value at the closest prior_target_date. If a > 0 and b is finite, set g = b / a and prediction = last_value * (1 + 0.5 * (g - 1)); otherwise prediction = last_value. For target_lag_days > 14, retain the parent long-lag rule: if there are at least 55 rows, use the admissions value at the history date closest to target_end_date - 364 days; otherwise use the median of all admissions. Clip the prediction to a finite nonnegative number and write it to ./working/prediction.json as {\"prediction\": number}.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short_lag triggers the damped transition branch; a=2776, b=4387, g~1.58, forecast=2516*(1+0.5*(g-1))~3246, finite and between 2516 and 4387."
      }
    },
    {
      "title": "Stale-level guarded annual anchor for long lags",
      "hypothesis": "For target_lag_days > 14, the parent's annual anchor is the dominant seasonal signal, but using only the single closest prior-year week can be noisy and produces repeated exact anchor forecasts. Add a small fixed weight of 0.1 to the last observed value: prediction = 0.9 * annual_anchor + 0.1 * last_value. Because the last value is months stale for these 7 long-lag origins, it is used only as a guard, not as the main mechanism. Expected effect is a small MAE reduction or lower variance on long-lag origins when the prior-year anchor is an outlier, with limited harm because the annual anchor remains dominant. In the fixed case this moves the forecast by only 10% of the anchor-last gap toward the stale level.",
      "rationale": "The parent's best regime uses an annual anchor for long-lag origins, and the supplied long_lag case shows the two inputs the method combines: last observed 2024-04-27=2337 and prior-year target anchor 2023-11-18=3422 for target 2024-11-16, so a small stale-level guard is a concrete refinement that preserves the annual mechanism.",
      "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date, and ./input/history.csv with columns date, admissions. Parse dates, sort by date, and if issue_date is present keep only rows with date <= issue_date. If 0 rows remain, write 0.0. If 1 row remains, write that admissions value. Compute last_date, last_value, and target_lag_days = (target_end_date - last_date).days. For target_lag_days <= 14, retain the parent short-lag persistence and predict last_value, isolating the long-lag change. For target_lag_days > 14, if there are at least 55 rows, set anchor_date = target_end_date - 364 days and annual_anchor to the admissions value at the history date closest to anchor_date; if there are fewer than 55 rows, predict the median of all admissions and stop. If annual_anchor is finite, prediction = 0.9 * annual_anchor + 0.1 * last_value; otherwise prediction = median of all admissions. Clip the prediction to a finite nonnegative number and write it to ./working/prediction.json as {\"prediction\": number}. No division is used, so zero-denominator handling is covered by the finite/nonnegative guard.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "long_lag target_lag=203 triggers the guarded annual branch; annual anchor 2023-11-18=3422 and last 2024-04-27=2337, prediction=0.9*3422+0.1*2337=3313.5, finite nonnegative."
      }
    }
  ]
}