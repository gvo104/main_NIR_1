{
  "directions": [
    {
      "title": "Linear trend extrapolation blended with 52-week seasonal",
      "hypothesis": "For short-lag origins the last 6-8 observations capture the current season's momentum. A linear trend projected to target_end_date better represents the expected level than the single last observation, which lags the trajectory by up to 2 weeks. Blending this trend projection with the 52-week seasonal point should reduce MAE on the 28 short-lag origins where the season is in a strong rising or falling phase.",
      "rationale": "In the short_lag fixed input the recent six values (287, 261, 548, 1070, 1440, 2516) show a steep upward trajectory. The parent uses only the last value (2516) as the non-seasonal component, ignoring that the trend projects well above 2516 two weeks later. The 52-week point (4387 at 2023-11-25) is from last year's peak. A trend-based non-seasonal component should land between the two, closer to the true target than either alone.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write 0. 3. Compute lag_days = (target_end_date - last_date).days, clamped >= 0. 4. If lag_days > 60: use the parent's seasonal-dominant logic (weight = max(14/(14+lag), 0.5) if a distinct y52 exists, else 14/(14+lag)); pred = (1-w)*last_val + w*y52. 5. If lag_days <= 60 (short-lag path): a. Find y52 as the nearest observation within 14 days of (target_end_date - 364 days); fallback y52 = last_val. b. Take the last K=8 observations (or all if fewer). Fit OLS linear regression: x = day-indices (0..K-1), y = admissions. c. Project to target: x_target = (target_end_date - date_of_first_fitted_obs).days / 7.0. trend_pred = intercept + slope * x_target. Clamp trend_pred to >= 0. d. If K < 4, set trend_pred = last_val (fallback). e. pred = 0.5 * trend_pred + 0.5 * y52. 6. Clamp final pred to non-negative finite. 7. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "prediction > 3451.5 (the parent's 0.5*2516+0.5*4387), because the linear trend projected 2 weeks forward from the steeply rising recent values exceeds the last observation 2516, making the blended result exceed the parent's blend."
      }
    },
    {
      "title": "Seasonal exponential smoothing (Holt-Winters additive, period 52)",
      "hypothesis": "A full seasonal decomposition using all available history estimates level, trend, and a 52-week seasonal shape simultaneously. For short-lag origins (2-week horizon) this should outperform the two-point blend because it captures the intra-seasonal position and recent level shift. For long-lag origins the multi-step forecast becomes unreliable, so fall back to the parent's seasonal-dominant blend.",
      "rationale": "The parent discards all but two data points (last observation and one 52-week reference). With 111 rows of history in the short_lag case, the seasonal shape, current level, and trend are all estimable. The recent rows show the season rising from 287 to 2516 over 6 weeks; a fitted model would encode this trajectory in its level and trend parameters rather than relying on a single endpoint.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write 0. 3. Compute lag_days = (target_end_date - last_date).days, clamped >= 0. 4. If lag_days > 28: use the parent's seasonal-dominant logic (same as parent code: find y52, compute weight with the >60-day adjustment, blend). 5. If lag_days <= 28 (short-lag path): a. Build a pandas Series indexed by date with admissions values. b. Compute steps = round((target_end_date - last_date).days / 7). c. Try: from statsmodels.tsa.holtwinters import ExponentialSmoothing; fit with trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'. Forecast `steps` periods ahead. Take the last forecast value as model_pred. d. Fallback: if the model raises any exception, or history has fewer than 104 rows, or model_pred is non-finite or negative, set model_pred = last_val. e. Also compute y52 (nearest obs within 14 days of target_end_date - 364d; fallback last_val). f. pred = 0.6 * model_pred + 0.4 * y52. 6. Clamp pred to non-negative finite. 7. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "prediction equals 2879.5 (the parent's seasonal-dominant result: 0.5*2337 + 0.5*3422), because lag_days=203 > 28 triggers the fallback to the parent's blend logic with weight=max(14/217, 0.5)=0.5."
      }
    }
  ]
}