{
  "directions": [
    {
      "title": "Persistence short-lag forecast",
      "hypothesis": "Linear extrapolation of the last 4 observations over 2 weeks amplifies week-to-week noise in flu admissions. Persistence (last observed value) is more stable because the 2-week gap is short relative to the seasonal timescale. Expected to recover the ~384 MAE regression from n004 (6235) to n010 (6619) on the 28 short-lag origins, particularly during flat or irregular periods where slope is noisy.",
      "rationale": "The parent's trend extrapolation produced MAE 6619.21, worse than the regime-switch ancestor n004 which used pure persistence for short-lag and achieved 6235.57. The 384-point regression is concentrated on short-lag origins (28 of 35), indicating the linear slope is a net negative signal at the 2-week horizon.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days = (target_end_date - last_observed_date).days. If target_lag_days <= 14: prediction = float(df['admissions'].iloc[-1]). If target_lag_days > 14: retain the parent's annual analogue logic (find row closest to target_end_date - 364 days; if fewer than 55 rows, use median of all observations). Fallbacks: 0 rows -> 0.0; 1 row -> that value. Clip to nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "prediction equals 2516.0 (the last observed value on 2024-11-09), not the trend-extrapolated ~3589 the parent would produce"
      }
    },
    {
      "title": "Weighted multi-point annual analogue for long-lag",
      "hypothesis": "A single annual analogue point is sensitive to one noisy week. Averaging the 3 closest observations to target_end_date - 364 days with inverse-distance weights reduces variance while preserving the seasonal signal. Expected small MAE reduction on the 7 long-lag origins where a single off-week could shift the forecast by hundreds of admissions.",
      "rationale": "The parent's long-lag branch selects exactly one row (argmin |date - (target-364d)|). In the long_lag fixed input, the closest point is 2023-11-18 with value 3422. Adjacent weeks (e.g., 2023-11-11, 2023-11-25) are also in the history and likely similar in magnitude; averaging them reduces the impact of any single anomalous week without changing the seasonal logic.",
      "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days. If target_lag_days <= 14: prediction = last observed value (persistence, per Direction 1). If target_lag_days > 14: compute anchor = target_end_date - 364 days. Find all rows in history within 21 days of anchor. If none exist, fall back to median of all observations. If 1-3 exist, compute weights = 1.0 / (1.0 + abs(date_diff).days) for each, normalize weights to sum to 1, and prediction = weighted sum of their admissions. If more than 3 exist, take the 3 closest. Clip to nonnegative. Fallbacks: 0 rows -> 0.0; 1 row -> that value. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"],
        "expected": "prediction is a weighted average of up to 3 observations near 2023-11-18 (anchor = 2024-11-16 minus 364d), with 3422 receiving the highest weight; result should be within 10% of 3422"
      }
    }
  ]
}