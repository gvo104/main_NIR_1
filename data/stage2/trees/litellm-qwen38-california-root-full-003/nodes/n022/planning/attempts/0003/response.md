{
  "directions": [
    {
      "title": "Short-lag persistence adjusted by prior-year week-to-week shape",
      "hypothesis": "At 14-day short lags, the parent discards the previous-year seasonal trajectory. Anchoring to the current last observation and scaling by the geometric mean of the prior-year target/current ratio should reduce MAE when the target week is expected to rise or fall relative to the last observed week, especially in active November flu periods; it should have little effect when the ratio is missing or close to 1.",
      "rationale": "The short_lag fixed input contains 2024-11-09=142, 2023-11-11=231, and 2023-11-25=459, giving a prior-year 14-day shape ratio of 459/231 that the current persistence branch ignores.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. Compute target_lag_days = (target_end_date - last_obs_date).days. If target_lag_days <= 28: set base to the last admissions value; if it is NaN, use the mean of the last 4 valid values; if none, base = 0. Compute d_last = last_obs_date - 364 days and d_target = target_end_date - 364 days. For each date, find the nearest history row within 14 days; if none, linearly interpolate between the nearest rows before and after if both exist, otherwise use the nearest available row. If both anchors are found and v_target > 0 and v_last > 0, shape = clip(v_target / v_last, 0.5, 2.0); if either is missing or v_last <= 0, shape = 1.0. prediction = base * sqrt(shape). If base is NaN and v_target is valid, use v_target; if no valid numeric result, use 0. If target_lag_days > 28: retain the parent long-lag blend unchanged, using its seasonal lookup, last-4 current level, 0.6/0.4 weights, and fallbacks. Finally clamp to a finite nonnegative number and write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short-lag branch: last=142 from 2024-11-09; 52w target anchor=459 from 2023-11-25; 52w last anchor=231 from 2023-11-11; shape=459/231; prediction=142*sqrt(shape)≈200.2, finite nonnegative."
      }
    },
    {
      "title": "Long-lag pure calendar-matched seasonal analog",
      "hypothesis": "For lags greater than 28 days, the last four observations may come from a different season and add off-season bias to a November forecast. Using only the calendar-matched 52-week-ago value should reduce MAE on the 7 long-lag origins when the latest observation is many months before target, while leaving the 28 short-lag origins unchanged.",
      "rationale": "n022's aggregate MAE 516.654 is slightly above n010's 516.028, and the long_lag fixed input has last observation 2024-04-27=151, 203 days before target, while the seasonal anchor 2023-11-18=360 is available.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. Compute target_lag_days = (target_end_date - last_obs_date).days. If target_lag_days <= 28: retain the parent persistence branch, using the last admissions value and falling back to the mean of the last 4 valid values if needed. If target_lag_days > 28: compute seasonal_val using the parent seasonal lookup: nearest row to target_end_date - 364 days if within 14 days; otherwise linear interpolation between nearest rows on either side if available, then nearest one-sided row; if fewer than 53 rows, use day-of-year matching with wrap-around. If seasonal_val cannot be determined, fall back to the last observation, then the overall mean, then 0. Set prediction = seasonal_val and do not compute or blend a current_level. If history is empty or all values invalid, prediction = 0. Clamp to a finite nonnegative number and write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "long-lag branch: target_lag_days=203; seasonal anchor=360 from 2023-11-18; prediction=360; 2024-04-27=151 is not used in the forecast."
      }
    }
  ]
}