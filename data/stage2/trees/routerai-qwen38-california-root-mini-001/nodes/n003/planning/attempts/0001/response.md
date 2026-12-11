{
  "directions": [
    {
      "title": "Seasonal Naive with Lag-Adaptive Persistence Blend",
      "hypothesis": "Flu admissions repeat annually with strong seasonality. For long-lag origins (161-203 days), the same calendar week last year is a direct and accurate predictor, while the parent's 6-week trend extrapolation over 23-29 weeks is unreliable. For short-lag origins (14 days), blending the seasonal value with the last observation captures both the seasonal baseline and any year-specific deviation. Expected MAE reduction primarily from the 7 long-lag origins where the parent is most damaged.",
      "rationale": "In the long_lag case, the last observation (2024-04-27) is 151 admissions and the target is 2024-11-16. The same week last year (2023-11-18) had 360 admissions. The parent's linear trend extrapolates from a spring level over ~29 weeks, which cannot reach the correct autumn magnitude. The seasonal value is directly observable in history and requires no extrapolation.",
      "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort by date. 2. Compute last_obs_date = df['date'].iloc[-1]; lag_days = (target_end_date - last_obs_date).days. 3. Compute seasonal_target_date = target_end_date - pd.Timedelta(days=364). Find the row in df whose date is closest to seasonal_target_date (min absolute difference). If that difference is <= 14 days, set seasonal_value = that row's admissions. Otherwise, take all rows within 21 days of seasonal_target_date and set seasonal_value = their median. If no rows exist within 21 days, set seasonal_value = median of all observations in the same calendar month as target_end_date from any year in history. If still no rows, set seasonal_value = last_obs_value (fallback). 4. Compute blend weight w_recent: if lag_days <= 21, w_recent = 0.7; elif lag_days <= 60, w_recent = 0.3; else w_recent = 0.0. 5. forecast = w_recent * last_obs_value + (1 - w_recent) * seasonal_value. 6. Clamp: forecast = max(0.0, forecast). If not finite, forecast = max(0.0, last_obs_value). 7. Write {'prediction': float(forecast)} to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "lag_days=203 so w_recent=0, forecast equals seasonal_value=360 (the 2023-11-18 observation, within 2 days of target-364=2023-11-18). Output should be 360.0."
      }
    },
    {
      "title": "Weighted Recent Average with Seasonal Fallback",
      "hypothesis": "A linearly-weighted average of the last 6 observations (most recent weighted highest) estimates the current admission level and mild direction without the instability of full linear extrapolation. It stays bounded within the range of recent observations, avoiding the overshoot/undershoot that a fitted trend produces when the slope is noisy. For long lags where recent values are from a different season, fall back to the same-week-last-year value. Expected to outperform the parent because it never extrapolates beyond the observed range on short lags, and uses the correct seasonal anchor on long lags.",
      "rationale": "The short_lag recent rows (30, 30, 70, 130, 89, 142) show a rising but noisy pattern. The parent's linear fit extrapolates beyond 142 based on the slope, which is sensitive to the single jump from 30 to 130. A weighted average (weights 1-6) gives ~101, staying within the observed range and reflecting the upward drift without overshooting. The persistence baseline (525 MAE) uses only the last value and ignores the broader recent context.",
      "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort by date. 2. Compute last_obs_date = df['date'].iloc[-1]; lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: take last min(6, len(df)) observations as y. Compute weights w = np.arange(1, len(y)+1, dtype=float). forecast = np.dot(w, y) / np.sum(w). This is the weighted recent average. 4. If lag_days > 28: compute seasonal_target_date = target_end_date - pd.Timedelta(days=364). Find the row closest to seasonal_target_date within 14 days. If found, forecast = that row's admissions. If not found, take rows within 21 days of seasonal_target_date and use their median. If none, forecast = median of last 12 observations. 5. Clamp: forecast = max(0.0, forecast). If not finite, forecast = max(0.0, df['admissions'].iloc[-1]). 6. Write {'prediction': float(forecast)} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "lag_days=14 (<=28), so weighted average of last 6 values [30,30,70,130,89,142] with weights [1..6]: (30+60+210+520+445+852)/21 = 2117/21 ≈ 100.8. Forecast should be approximately 100.8, within the observed range [30,142]."
      }
    }
  ]
}