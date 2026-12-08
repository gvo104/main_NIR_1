{
  "directions": [
    {
      "title": "Damped Holt trend for short-lag origins",
      "hypothesis": "Linear extrapolation on 6 points overshoots during deceleration and undershoots during acceleration of flu season. A damped Holt exponential smoothing (phi≈0.85) on the last 10 observations produces a forecast that adapts to current momentum while damping the trend, reducing MAE on the 28 short-lag origins where the parent's linear fit is most active.",
      "rationale": "The parent's MAE (6353.98) is slightly worse than the persistence baseline (6332.71), indicating the linear trend component adds net error. In the short_lag case, admissions accelerate from 287 to 2516 over 6 weeks; a linear fit extrapolates ~2975 for the target, but the true seasonal shape is convex (exponential-like), so a damped trend that captures recent acceleration without full linear extrapolation should track the actual trajectory more closely.",
      "implementation_instructions": "1. Read task.json and history.csv as before. Compute target_lag_days from last observation to target_end_date. 2. If target_lag_days <= 14 and n_rows >= 6: Extract last min(10, n_rows) admissions values. Initialize Holt's method: S[0]=y[0], T[0]=y[1]-y[0]. For t=1..n-1: S[t]=alpha*y[t]+(1-alpha)*(S[t-1]+T[t-1]); T[t]=beta*(S[t]-S[t-1])+(1-beta)*phi*T[t-1]. Use alpha=0.5, beta=0.3, phi=0.85. Forecast = S[n-1] + sum_{h=1}^{H} phi^h * T[n-1], where H=round(target_lag_days/7). 3. If target_lag_days > 14: keep parent's annual analogue logic (closest observation to target_end_date - 364 days). 4. Fallbacks: if n_rows < 4, use last observed value. If n_rows < 6 for short-lag, use last observed value. Clip prediction to max(0, result). 5. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09", "2024-10-26"],
        "expected": "Forecast should be between 2516 (last observed) and 4500, reflecting damped acceleration. The damped trend forecast will be lower than the parent's linear extrapolation (~2975) because phi=0.85 dampens the trend component over 2-step horizon, but higher than the last value due to positive momentum."
      }
    },
    {
      "title": "Season-intensity ratio scaling for long-lag origins",
      "hypothesis": "The annual analogue alone (MAE 9213.83 in n001) fails because flu season intensity varies substantially year-to-year. Scaling the annual analogue by a season-intensity ratio—computed as the median of week-over-week-year ratios from overlapping spring periods—corrects for inter-seasonal variation and should reduce error on the 7 long-lag origins (161-203 day gaps).",
      "rationale": "In the long_lag case, the annual analogue for target 2024-11-16 maps to 2023-11-18 (admissions=3422). However, the 2023-24 season appears much stronger than 2022-23: comparing 2024-04-27 (2337) to 2023-04-29 (909) gives a ratio of ~2.57, indicating the current season is running ~2.5x stronger. An unscaled analogue of 3422 would significantly underpredict the November 2024 target.",
      "implementation_instructions": "1. Read task.json and history.csv. Compute target_lag_days. 2. If target_lag_days > 14 and n_rows >= 55: Find the annual analogue (closest observation to target_end_date - 364 days), call it A. 3. Compute season-intensity ratio: For each observation d in the last 12 weeks of available history, find the observation closest to d - 364 days. If found and its value > 0, compute ratio r = admissions[d] / admissions[d-364]. Collect all such ratios. 4. If at least 3 valid ratios exist: ratio = clip(median(ratios), 0.5, 3.0). Prediction = A * ratio. 5. If fewer than 3 valid ratios: fall back to A (unscaled annual analogue). 6. If n_rows < 55: use median of all admissions (parent fallback). 7. If target_lag_days <= 14: use parent's linear trend logic unchanged. 8. Clip to max(0, prediction). Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"],
        "expected": "The ratio between 2024-04-27 (2337) and 2023-04-29 (909) is ~2.57. With multiple spring ratios available, the clipped median ratio should be in [1.5, 3.0]. The scaled forecast = 3422 * ratio should be substantially higher than the unscaled annual analogue of 3422, landing in the range [5000, 10000]."
      }
    }
  ]
}