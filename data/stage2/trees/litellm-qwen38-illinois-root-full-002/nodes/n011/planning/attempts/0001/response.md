{
  "directions": [
    {
      "title": "Damped trend extrapolation for short-lag origins",
      "hypothesis": "Short-lag origins (28/35) currently use persistence which ignores the current trajectory. During flu season growth or decline phases, a damped linear trend extrapolation captures directional movement and reduces MAE. Expected effect: 5-15 point MAE reduction on short-lag origins when the season is in a clear trend phase (rising or falling).",
      "rationale": "The short_lag fixed input shows recent values 2, 1, 5, 12, 27, 34 over six weeks with a clear accelerating upward trend. Persistence would predict 34 for 2024-11-23, but the trajectory strongly suggests the true value is higher. The 28 short-lag origins dominate the overall MAE, so even modest per-origin improvements yield significant total gain.",
      "implementation_instructions": "For target_lag_days <= 28: (1) Take the last min(6, n) observations from history. (2) If n < 3, fall back to persistence (last value). (3) Fit a simple linear regression with x = week index (0, 1, 2, ...) and y = admissions. (4) Compute slope from the regression. (5) Compute steps_ahead = (target_end_date - last_obs_date).days / 7. (6) prediction = last_value + 0.85 * slope * steps_ahead. (7) Clamp to max(0, prediction). Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback: if fewer than 3 rows, use last observed value. If slope is negative and prediction would go below 0, clamp to 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "prediction > 34, because the last 6 values (2,1,5,12,27,34) show a clear upward trend and the damped extrapolation to 2024-11-23 (2 weeks after 2024-11-09) must exceed the last observed value of 34."
      }
    },
    {
      "title": "52-week single-year seasonal analogue for long-lag origins",
      "hypothesis": "The parent's multi-year averaging dilutes the seasonal signal by mixing values from years with different peak timing and intensity. The single closest observation at exactly 364 days (52 weeks) prior is a more precise seasonal match on the weekly grid. Expected effect: approximately 50-point MAE reduction on the 7 long-lag origins, recovering the level seen in n004 (MAE 265.09 vs parent's 275.18).",
      "rationale": "n004 used a single-year seasonal analogue for long-lag origins and achieved MAE 265.09. n011 (parent) changed this to multi-year averaging and achieved MAE 275.18. The 10-point overall difference corresponds to roughly 50 points worse on the 7 long-lag origins, demonstrating that averaging across years with different flu season characteristics introduces bias.",
      "implementation_instructions": "For target_lag_days > 28: (1) Compute anchor = target_end_date - 364 days (exact 52-week offset, aligning to the Saturday weekly grid). (2) Find the observation in history with the smallest absolute date difference to anchor. (3) If the closest observation is within 7 days of anchor, use its value directly. (4) If no observation within 7 days, expand search to 14 days and use the closest. (5) If still no observation within 14 days, fall back to the median of all observations in the same calendar month as target_end_date. (6) If history is empty, prediction = 0. Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback chain: closest within 7d -> closest within 14d -> same-month median -> overall median -> 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18"],
        "expected": "prediction = 72, because target_end_date 2024-11-16 minus 364 days equals 2023-11-18 exactly, and the calendar_rows show admissions = 72 on that date."
      }
    }
  ]
}