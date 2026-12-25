{
  "directions": [
    {
      "title": "Seasonal-Ratio-Primary Short-Lag Forecast",
      "hypothesis": "Parent aggregate 419 is above the seasonal-ratio ancestor 399, while the parent short-lag branch still blends 50/50 with a 6-week trend. The previous-year ratio from last released week to target analogue is a direct same-season level signal; using it as primary when both analogues exist should reduce MAE on the 28 short-lag origins, especially in accelerating winter weeks, and the fixed short_lag case will prioritize 459/231 over a volatile trend.",
      "rationale": "Fixed short_lag shows 2024-11-09=142, 2023-11-25=459, and 2023-11-11=231, so the previous-year ratio is 459/231 about 1.99, a clear seasonal acceleration signal.",
      "implementation_instructions": "Load ./input/history.csv and ./input/task.json; sort by date and align to target_end_date. Compute last_date and gap_days. For gap_days <= 28 and n >= 3: compute damped_trend exactly as the parent from last min(6,n) weeks with phi=0.7. Using 364-day shifts to preserve the Saturday cycle, find target_analogue = closest admission within 14 days of target_end_date-364 days and last_obs_analogue = closest admission within 14 days of last_date-364 days. If both exist, last_obs > 5, and last_obs_analogue > 5, set forecast = last_obs * target_analogue / last_obs_analogue. If any prerequisite is missing, use damped_trend if finite; otherwise use the mean of the last min(4,n) observations. For gap_days > 28, keep the parent long-lag windowed analogue and fallback unchanged. Clip the final value to 0 and replace nonfinite values with 0. No model training is used; all estimates come from released history and calendar dates.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "short-lag branch; 2023-11-11=231 > 5, so prediction equals max(0, 142 * 459 / 231) about 282.15, finite and nonnegative."
      }
    },
    {
      "title": "Bounded Seasonal Carry-Over Long-Lag Scaling",
      "hypothesis": "For the 7 long-lag origins, the parent's previous-year winter analogue assumes the current year follows the previous year. The last released observation and its prior-year analogue can indicate a year-over-year shift; a bounded multiplier on the parent long-lag base should reduce bias when the current year is atypical and remain near no-op when the ratio is close to 1. In the fixed long_lag case the 151/26 spring difference becomes a conservative 1.4 multiplier.",
      "rationale": "Fixed long_lag shows the parent can use target analogue 2023-11-18=360 but discards last released 2024-04-27=151 and its annual analogue 2023-04-29=26, a large current-year versus previous-year spring level difference.",
      "implementation_instructions": "Keep the parent inputs, sorting, gap split, and short-lag logic unchanged. For gap_days > 28, first compute base_forecast using the parent long-lag logic: windowed analogue around target_end_date-364, optionally windowed analogue around target_end_date-728 with the parent 0.7/0.3 blend, and last-4-mean fallback. Use 364-day shifts to preserve the Saturday cycle. Find last_obs_analogue within 14 days of last_date-364. If last_obs > 5 and last_obs_analogue > 5, raw_ratio = last_obs / last_obs_analogue; otherwise raw_ratio = 1. Clip raw_ratio to [0.5, 2.0] and set scale = 1 + 0.4 * (clipped_ratio - 1). Multiply base_forecast by scale. If base_forecast is missing or nonfinite, use the mean of the last min(4,n) observations; if n=0 use 0. Clip the final forecast to 0 and replace nonfinite values with 0. Operations are deterministic and use only released rows.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "long-lag branch; 151/26 is clipped to 2 and scale=1.4, so prediction=1.4*parent long-lag base, where base uses 2023-11-18=360 in the one-year window; finite nonnegative."
      }
    }
  ]
}