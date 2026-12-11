{
  "directions": [
    {
      "title": "Lag-Adaptive Recency-Weighted Forecast",
      "hypothesis": "The parent uses a 52-week analogue for all origins, but 28/35 origins have only a 14-day gap where recent observations are far more informative than a value from 52 weeks prior. Branching on the gap between last observation and target_end_date and using a recency-weighted average of the last 4 weeks for short-lag origins should dramatically reduce MAE on those 28 origins while retaining the analogue for the 7 long-lag origins where it is the best available signal.",
      "rationale": "The parent's MAE (896.86) is far worse than the persistence baseline (525.77) despite using a seasonal mechanism. In the short_lag case, the last observation (142 on 2024-11-09) is only 14 days before target, yet the parent would use the 52-week analogue value of 459 (from 2023-11-25, 2 days from the exact analogue date 2023-11-23). The recent values (30, 30, 70, 130, 89, 142) are in a completely different regime from 459, indicating the analogue is inappropriate for short-lag predictions.",
      "implementation_instructions": "Read task.json to get target_end_date. Read history.csv, sort by date. Compute gap_days = (target_end_date - last_observed_date).days. If gap_days <= 28: take the last 4 observations (or fewer if history is short), apply weights [0.1, 0.2, 0.3, 0.4] from oldest to newest, forecast = weighted sum. If fewer than 4 observations exist, use uniform weights over available ones. If gap_days > 28: compute analogue_date = target_end_date - 364 days, find the closest observation within ±7 days and use its value. If no observation within ±7 days, fall back to the median of observations in the same calendar month of the prior year. If that is also empty, use the overall median. Ensure forecast is finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Gap is 14 days (≤28), so the method enters the recency branch. Forecast = 0.1*70 + 0.2*130 + 0.3*89 + 0.4*142 = 116.5, which is in the range of recent values and far from the 52-week analogue value of 459."
      }
    },
    {
      "title": "Lag-Adaptive Trend Extrapolation for Short-Lag",
      "hypothesis": "For short-lag origins, flu admissions are often in a rapid growth or decay phase. A linear trend fitted to the last 4 weeks and extrapolated one week forward captures momentum that a weighted average smooths away. In the short_lag case the recent values (70, 130, 89, 142) show an upward trend with slope ≈ 17.5/week, suggesting the next week will be higher than the weighted average. This should improve accuracy when the season is accelerating or decelerating, which is the common case 2 weeks into a flu season.",
      "rationale": "In the short_lag case, the last 4 values (70, 130, 89, 142) show a clear upward trajectory despite one dip, indicating the flu season is building. A weighted average gives 116.5, but the trend extrapolation gives ~151.5, closer to the most recent value (142) and consistent with the seasonal acceleration pattern. The parent's 52-week analogue (459) is in a completely different regime, confirming that short-lag predictions should be based on recent dynamics.",
      "implementation_instructions": "Read task.json for target_end_date. Read history.csv, sort by date. Compute gap_days = (target_end_date - last_observed_date).days. If gap_days <= 28: take the last 4 observations (or as many as available, minimum 2). Fit a least-squares line with x = [0, 1, ..., n-1] and y = the admission values. Extrapolate to x = n (one step beyond the last observation). Clamp the result to be nonnegative. If n < 2, use the last observation directly. If gap_days > 28: compute analogue_date = target_end_date - 364 days, find closest observation within ±7 days and use its value. Fallback chain: median of same calendar month prior year, then overall median. Ensure forecast is finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Gap is 14 days (≤28), so the method enters the trend branch. Fitting a line to (0,70),(1,130),(2,89),(3,142) gives slope ≈ 17.5, intercept ≈ 81.5, and extrapolation to x=4 yields ≈ 151.5. The forecast should be above 142 (the last observed value), reflecting the upward trend."
      }
    }
  ]
}