{
  "directions": [
    {
      "title": "Restore phase-adaptive SWLY/trend blend",
      "hypothesis": "The target-week level is better captured by same-week-last-year plus a short momentum adjustment when the target is near the latest observation, and by the same-week-last-year anchor alone when the target is more than 60 days ahead. Replacing the parent's primary multiplicative ratio with the ancestor's additive phase-adaptive blend should reduce MAE because ancestor n015 scored 233.05 versus the parent's 402.75, while avoiding 20+ week trend extrapolation on the seven long-lag origins.",
      "rationale": "The aggregate score shows the multiplicative parent is worse than the phase-adaptive SWLY/trend ancestor (402.75 vs 233.05), and the fixed long_lag case has a 203-day gap from 2024-04-27 to 2024-11-16 with an available calendar anchor 2023-11-18=72.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse dates and keep only rows with date <= issue_date. Let last_obs_date be the final history date and lag_days=(target_end_date-last_obs_date).days. Compute swly_date=target_end_date-364 days and find the closest history date within 7 days as swly_value; if none, set swly_value to None. Compute a linear trend and slope from the last min(6,n) rows, extrapolated to target_end_date; if n<3 use the last value; if Sxx is zero use slope 0; clamp trend to 0. If any value is NaN or infinite, replace it with the median of the last min(4,n) values, or 0 if history is empty. If swly_value is None, forecast the trend value if available, else the median fallback. If swly_value is available, use the parent's phase_adaptive_blend logic: if lag_days>60 return swly_value; otherwise find the closest row within 14 days of swly_date excluding the swly row, tie to earliest date, estimate last_year_slope, and choose weight 0.5 for missing/weak slopes, 0.6 for same-sign slopes, and 0.4 for opposite signs; forecast=weight*swly_value+(1-weight)*trend_forecast. Do not compute or use YoY ratios. Clamp to a finite nonnegative float and write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "With last observation 2024-04-27 and target 2024-11-16, lag_days=203 triggers the long-lag branch; swly_value=72 from 2023-11-18, so the written prediction is 72.0."
      }
    },
    {
      "title": "Short-lag phase-gated robust YoY ratio",
      "hypothesis": "On the 28 short-lag origins, relative seasonal intensity is useful when this year and last year are in the same phase, but the parent's unweighted last-3 ratio is vulnerable to small last-year denominators and out-of-phase targets. A recency-weighted, clipped, shrunk YoY ratio gated by phase and lag, with a seasonal-blend fallback, should preserve the parent's useful multiplicative signal while lowering MAE relative to 402.75.",
      "rationale": "The fixed short_lag case supplies a concrete usable YoY pair: current 2024-11-09=34, counterpart 2023-11-11=54, and target anchor 2023-11-25=102, while both visible recent and last-year movements are rising; the parent's aggregate MAE 402.75 shows its simple ratio path is not robust enough overall.",
      "implementation_instructions": "Read inputs, parse dates, and keep only rows with date <= issue_date. Compute target_end_date, last_obs_date, lag_days, swly_date=target_end_date-364 days, and swly_value as the closest history row within 7 days. Compute trend_forecast and this_year_slope from the last min(6,n) rows as in the parent; if n<3 use the last value or 0. If lag_days>60: forecast=swly_value if not None, else the median of the last min(4,n) values or 0; write a finite nonnegative number and stop. For lag_days<=60, if swly_value is None or swly_value<=0, fall back to trend_forecast if n>=3, else the median of the last min(4,n) values or 0. Otherwise collect ratios from the last min(6,n) observations: for each row date d and value v, find d-364 days within 7 days; include v/last_year_value only when last_year_value>0 and finite; cap each ratio at 4.0; weight by recency, oldest 1 through newest m; compute weighted mean raw_ratio. If no valid ratio exists, fall back to the phase-adaptive blend. If a valid ratio exists, estimate last_year_slope from the row closest to swly_date-14 days within 7 days; if absent, use the closest row before swly_date within 14 days; if absent, treat the slope as missing. If this_year_slope and last_year_slope both have absolute value at least 3 and the same sign, set ratio_used=1+0.7*(raw_ratio-1), clip ratio_used to [0.25,3.0], and forecast=swly_value*ratio_used. If the phase gate fails, use the phase-adaptive blend: weight 0.5 for missing/weak slopes, 0.6 for same sign, 0.4 for opposite; forecast=weight*swly_value+(1-weight)*max(0,trend_forecast). If any value is NaN or infinite, replace it with the median of the last min(4,n) values or 0, clamp to nonnegative, and write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "With target_lag_days=14, swly_value=102 from 2023-11-25; 2024-11-09=34 matches 2023-11-11=54, producing a valid ratio, and the rising recent/last-year slopes pass the phase gate, so the program takes the short-lag YoY-ratio branch and returns a finite nonnegative value derived from 102 times a shrunk/weighted ratio."
      }
    }
  ]
}