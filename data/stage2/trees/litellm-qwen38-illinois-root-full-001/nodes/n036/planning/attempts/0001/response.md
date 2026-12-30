{
  "directions": [
    {
      "title": "Additive seasonal Holt-Winters ETS",
      "hypothesis": "Replacing the parent's multiplicative seasonal component with additive seasonal ETS should improve MAE when off-season values are near zero and in-season ramps are not strictly proportional; the short-lag 2-step case remains a within-season additive forecast, while long lags avoid multiplicative extrapolation of a +1 shifted series.",
      "rationale": "Ancestor n007 additive seasonal HW had MAE 252.94, better than selected multiplicative parent n036 MAE 436.36, so additive seasonality is a stronger released-data assumption overall.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date. Sort by date, deduplicate, reindex to W-SAT from first to last released date, linear interpolate then ffill. Let last_date and last_value be the final resampled row. steps = (target_end_date - last_date).days // 7. If steps <= 0, prediction = last_value. If len(y) >= 105, fit ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated') and take forecast(steps)[-1]; the model uses only released rows up to last_date and forecasts the calendar step count to target_end_date. If len(y) < 105 or fit fails, fit ExponentialSmoothing(y, trend='add', damped_trend=True) when len(y) >= 3, otherwise use last_value. If any exception or nonfinite result occurs, use last_value; clamp final to >= 0 and write finite JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "With released last row 2024-11-09=34 and prior-year row 2023-11-25=102, steps=2 and n_obs>=105 trigger the additive seasonal ETS branch; output is finite nonnegative."
      }
    },
    {
      "title": "Prior-year same-week seasonal naive for long lags",
      "hypothesis": "For targets more than 12 weeks after the last released observation, the prior-year same-week count is a more reliable seasonal signal than extrapolating trend and seasonality; using it for the 161-203-day-lag validation origins should reduce MAE, while short-lag origins use additive ETS as fallback.",
      "rationale": "In long_lag, target_end_date 2024-11-16 is 364 days after released calendar row 2023-11-18 with admissions 72, giving a direct same-week seasonal anchor that the parent's 29-step HW does not explicitly use.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date. Sort by date, deduplicate. last_date is the final released date; last_value its admissions. lag_days = (target_end_date - last_date).days; lag_weeks = lag_days / 7. If lag_weeks < 12, use an additive ETS fallback: if target_end_date <= last_date use last_value; otherwise reindex to W-SAT, interpolate/ffill, fit additive seasonal ETS if enough rows, else damped trend, else last_value. If lag_weeks >= 12, compute prior_week = target_end_date - 364 days. Search released history for exact prior_week; if absent, use nearest date within 7 days. If found, prediction is that released value. If no date is within 7 days, use the median of released rows in [prior_week-28d, prior_week+28d]; if empty, median of last 12 released rows; if fewer than 3 rows, last_value. No ratio denominator is used, so zero denominators are not applicable; clamp to >=0 and write finite JSON.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "With last row 2024-04-27=86, lag_weeks=29 triggers the long branch; prior_week 2023-11-18=72 is found, so prediction = 72.0."
      }
    }
  ]
}