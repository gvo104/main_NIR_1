{
  "directions": [
    {
      "title": "Holt-Winters additive seasonal exponential smoothing",
      "hypothesis": "An explicit decomposition of level, trend, and 52-week seasonality from the full history provides a more robust short-horizon forecast than a single-year ratio. Expected to reduce MAE on the 28 short-lag origins by capturing the seasonal shape and recent level simultaneously, rather than scaling one point by one ratio.",
      "rationale": "The parent scales the last value by a single-year ratio (701/462 in the short_lag case). With 111 rows spanning 2+ years, the seasonal pattern is estimable from multiple cycles, and a fitted model uses all that information rather than discarding it.",
      "implementation_instructions": "Steps: (1) Load history.csv and task.json as in parent. (2) Compute gap = (target_end_date - last_date).days. (3) If gap <= 60: compute h = round(gap / 7) (number of weekly steps to forecast). Fit statsmodels.tsa.holtwinters.ExponentialSmoothing with trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated' on the admissions series indexed by date. Call fit() then forecast(h). If h > 1, sum is not needed; forecast(h) returns the value at step h. (4) If gap > 60: use parent's annual analogue logic (find closest to target_end_date - 364 within 14 days; fallback to median). (5) Fallback: if HW fit raises an exception or produces non-finite values, fall back to parent's seasonal ratio logic (last_value * row_b/row_a). (6) Clamp to max(0, value). Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback for missing prerequisites: if fewer than 2 full seasonal cycles (< 104 rows), skip HW and use parent's ratio logic directly.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "Forecast is finite, nonnegative, and greater than 347 (last observed value on 2024-11-09), reflecting the seasonal increase into late November as shown by 2023-11-25=701 vs 2023-11-11=462."
      }
    },
    {
      "title": "Multi-year averaged seasonal ratio and annual analogue",
      "hypothesis": "Averaging the seasonal ratio (short-lag) or annual analogue value (long-lag) across all available years reduces variance in the estimate compared to using a single year. Expected benefit is most pronounced when one year's ratio is an outlier due to an unusually mild or severe flu season.",
      "rationale": "The parent uses only the most recent year's ratio (row_b/row_a). The history extends back to 2022-10-01, providing a second year of data for ratio computation. In the long_lag case, the 2023-11-18 value (652) can be cross-checked against the 2022 analogue.",
      "implementation_instructions": "Steps: (1) Load history.csv and task.json. (2) Compute gap. (3) If gap <= 60: For k=1,2,...: compute row_a_k = closest observation to (last_date - 364*k) within 14 days; row_b_k = closest observation to (target_end_date - 364*k) within 14 days. If both found and row_a_k > 0, record ratio_k = row_b_k / row_a_k. Stop when no more years can be found (max k=3). If at least one ratio exists, prediction = last_value * mean(ratios). Fallback: if zero ratios, use last_value. (4) If gap > 60: For k=1,2,...: find closest observation to (target_end_date - 364*k) within 14 days. Collect values. If at least one found, prediction = mean(values). Fallback: median of all observations. (5) Clamp to max(0, value). Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback for zero denominators: skip that year's ratio if row_a_k == 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Prediction equals the mean of available annual analogue values (closest to target_end_date minus k*364 days). With 2023-11-18=652 as the primary analogue, prediction is finite, nonnegative, and within [min_analogue, max_analogue] of the collected values."
      }
    }
  ]
}