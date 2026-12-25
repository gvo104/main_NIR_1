{
  "directions": [
    {
      "title": "Short-lag additive seasonal ETS",
      "hypothesis": "For 14-day-lag origins, fit additive trend and 52-week seasonality to all weekly admissions available before the issue date. Expected effect: lower MAE than raw persistence when the final week is noisy inside a trending seasonal rise, while staying close to the recent level if the series is flat.",
      "rationale": "short_lag contains 2024-11-09=142, 2024-10-26=130, and prior-year seasonal rows 2023-11-25=459 and 2023-11-11=231, so the parent's last-observation-only branch discards usable seasonal and trend information.",
      "implementation_instructions": "Replace only the target_lag_days <= 28 branch. Parse task.json and history.csv; filter date <= issue_date; sort by date. If no rows, write 0. Let h = max(1, int(np.ceil((target_end_date - last_date).days / 7))). If n >= 53, fit statsmodels.tsa.holtwinters.ExponentialSmoothing with endog=admissions, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'; take the last value of model.fit().forecast(h), clip to >=0. If n < 53, use persistence. If fitting raises or result is nonfinite, fallback to persistence y[-1]. Keep the parent's long-lag seasonal-naive branch unchanged. Required inputs are ./input/history.csv and ./input/task.json; no future rows are used, and the 52-week seasonal period matches the weekly calendar. Deterministic; no zero denominators are introduced.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2024-10-26"
        ],
        "expected": "lag=14, so the short ETS branch is taken; it uses 2024-11-09=142 and seasonal information near 2023-11-25=459 to forecast 2 weekly steps, producing a finite nonnegative value rather than n008's raw persistence branch."
      }
    },
    {
      "title": "Long-lag seasonal anchor with YoY level scaling",
      "hypothesis": "For 161-203-day-lag origins, last data are from spring while target is late fall. Multiply the closest prior-year same-week value by a recent-year/spring prior-year level ratio. Expected effect: lower MAE on long-lag origins when current-year severity differs from last year; if levels match, it reduces to the parent seasonal naive.",
      "rationale": "long_lag has 2023-11-18=360 as the closest prior-year anchor, while 2024-04-27=151 versus 2023-04-29=26 shows a large year-over-year spring level shift that the parent's unadjusted seasonal naive ignores.",
      "implementation_instructions": "Replace only target_lag_days > 28. Parse/filter as above. Anchor: closest row to target_end_date - 364 days; if within 14 days use it, else mean of same month in prior year, else overall mean; if no rows use 0. current window: rows > last_date - 91 days and <= last_date. prior window: rows > (last_date - 364 days) - 91 days and <= (last_date - 364 days). ratio = mean(current)/mean(prior) when both windows are nonempty and prior mean > 1e-9; otherwise ratio = 1; clip ratio to [0.25, 4.0]. prediction = anchor * ratio; if nonfinite use anchor; if nonfinite anchor use overall mean; clip to >=0. Keep short-lag persistence unchanged. Required inputs: history.csv and task.json. Fallbacks handle empty windows, zero prior denominator, and missing anchor.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "lag=203, so the long branch uses 2023-11-18=360 as anchor; the ratio endpoints 2024-04-27=151 and 2023-04-29=26 are available, so it writes a finite nonnegative scaled forecast, not n008's unadjusted 360 unless the clipped ratio equals 1."
      }
    }
  ]
}