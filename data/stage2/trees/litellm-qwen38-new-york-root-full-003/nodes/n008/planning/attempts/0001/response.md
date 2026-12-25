{
  "directions": [
    {
      "title": "Pure persistence for short lag",
      "hypothesis": "Using the single most recent observation as the forecast for short-lag origins (gap ≤ 21 days) will reduce MAE compared to the parent's 4-point weighted average, because the weighted average dilutes the most recent signal. Expected effect: MAE drops toward or below 370 on the 28 short-lag origins.",
      "rationale": "The ancestor persistence baseline (n000) achieved MAE 370.46, substantially better than the parent's 506.24. Since 28 of 35 validation origins have gap = 14 days and the parent's only difference from persistence on those origins is the 4-point weighted average, the weighted averaging is the primary source of degradation.",
      "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv, sort by date. 2. If n < 1, predict 0. 3. Compute gap_days = (target_end_date - last_obs_date).days. 4. If gap_days <= 21: pred = last observed admissions value (pure persistence). 5. If gap_days > 21: find the observation closest to (target_end_date - 365 days) within ±21 days; if found use that value, else fall back to the two-harmonic sinusoid (same as parent's sinusoid_fallback). 6. Clip to max(0, pred). 7. Write prediction.json. Fallback: if n < 1, predict 0. If the seasonal analogue search finds no observation within ±21 days, use sinusoid_fallback.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09"],
        "expected": "prediction equals 55 (the admissions value on the last observation date 2024-11-09)"
      }
    },
    {
      "title": "Damped trend extrapolation for short lag",
      "hypothesis": "A damped linear trend over the last 4 observations, extrapolated one step forward, will capture short-term epidemic momentum (rising or falling) that neither persistence nor weighted average can represent. Expected effect: on origins where admissions are in a clear trend phase (ramp-up or ramp-down), the damped trend reduces MAE relative to flat persistence by tracking the direction of change.",
      "rationale": "In the short_lag fixed input, the last 6 observations are 7, 0, 5, 7, 15, 55, showing a clear upward trend in the final weeks. The last value (55) is 3.7× the value two weeks prior (15), indicating an active epidemic ramp-up where a flat forecast at 55 would under-predict if momentum continues.",
      "implementation_instructions": "1. Read task.json and history.csv as before. 2. If n < 1, predict 0. 3. Compute gap_days. 4. If gap_days <= 21 and n >= 3: take last k = min(4, n) observations. Fit OLS regression y = a + b*x where x = [0, 1, ..., k-1]. Compute damped prediction: pred = y[-1] + 0.6 * b. If n < 3, fall back to persistence (last value). 5. If gap_days > 21: use parent's seasonal analogue logic (closest observation to target_end_date - 365 days within ±21 days; else sinusoid_fallback). 6. Clip to max(0, pred). 7. Write prediction.json. Fallback: if n < 3, use last observed value. If b is negative and pred < 0, clip to 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "prediction strictly greater than 55, since the trend over the last 4 observations (5, 7, 15, 55) is strongly upward with positive slope"
      }
    }
  ]
}