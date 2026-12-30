{
  "directions": [
    {
      "title": "Last-observation persistence with seasonal fallback",
      "hypothesis": "For 14-day lags (28/35 origins), the most recent observation captures the current epidemic state better than a 4-week mean, especially during trend phases. Using the last value directly should match or beat the n000 persistence baseline (MAE 275.23) on short-lag origins while retaining seasonal logic for the 7 long-lag origins where the last observation is 5-6 months stale.",
      "rationale": "The n000 persistence baseline achieves MAE 275.23, far below the parent's 404.96. The parent's recent_level uses mean of last 4, which underestimates during growth (e.g., short_lag case: values 2,1,5,12,27,34 give mean-of-4=19.5 vs last=34). The 28 short-lag origins dominate the score, and the last observation is a stronger signal than the 4-week average when the series is trending.",
      "implementation_instructions": "Read task.json for target_end_date. Read history.csv, sort by date. Compute target_lag_days = (target_end_date - last_obs_date).days. If target_lag_days <= 14: prediction = last observed admissions value (persistence). Else: compute seasonal_analogue as in the parent (find observation closest to target_end_date - 365 days within ±14 days; if none, mean of 3 nearest; if n_rows < 53, median of same-month ±1). prediction = seasonal_analogue. Clip to [0, inf]. Fallback: if history is empty, prediction = 0.0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "prediction equals 34 (the last observed value on 2024-11-09), since target_lag_days=14 triggers the persistence branch"
      }
    },
    {
      "title": "Linear trend extrapolation for short lags",
      "hypothesis": "During epidemic growth or decline, a linear trend fitted to the last 6 observations and extrapolated one week to target_end_date outperforms both persistence and mean-of-4 by capturing the direction and rate of change. Expected benefit on short-lag origins where the series is in a clear trend phase (e.g., accelerating growth in early flu season).",
      "rationale": "In the short_lag case, the last 6 values (2,1,5,12,27,34) show clear accelerating growth. A linear fit gives slope≈7.0/week, extrapolating to 38 at the target week—higher than persistence (34) and much higher than mean-of-4 (19.5). The seasonal analogue (≈102 from 2023-11-25) is too high for the current trajectory, so a trend-based short-term forecast sits between persistence and the seasonal value, likely closer to truth during the ramp-up phase.",
      "implementation_instructions": "Read task.json and history.csv as before. Compute target_lag_days. If target_lag_days <= 14: take the last min(6, n_rows) observations. If n_rows >= 3, fit OLS linear regression (x = 0..n-1, y = admissions). Extrapolate to x = n (one step beyond last observation). prediction = max(0, intercept + slope * n). If n_rows < 3, fall back to the last observed value. If target_lag_days > 14: use seasonal_analogue (same logic as parent: closest obs to target_end_date-365 within ±14 days, else mean of 3 nearest, else same-month median for n<53). Fallback: if all admissions are zero, prediction = 0.0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "prediction is approximately 38 (linear extrapolation of last 6 values 2,1,5,12,27,34 with slope≈7 gives intercept≈-4, value at x=6 is 38), which is strictly greater than the last observed value of 34"
      }
    }
  ]
}