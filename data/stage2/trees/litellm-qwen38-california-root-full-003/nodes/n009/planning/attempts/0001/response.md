{
  "directions": [
    {
      "title": "Blend Holt-Winters with seasonal naive anchor",
      "hypothesis": "For short-lag origins (14 days), the damped-trend HW model under-predicts during rapid seasonal onset because the damping factor attenuates the trend. Blending with the seasonal naive (last year same week) anchors the forecast to the previous year's peak magnitude, reducing under-prediction when the current season is tracking at or above last year's level.",
      "rationale": "In the short_lag fixed input, the last 6 weeks show a steep rise (30, 30, 70, 130, 89, 142) while the seasonal naive anchor at 2023-11-25 is 459. The damped HW trend will likely predict well below 459, suggesting the blend will pull the forecast upward toward the seasonal peak, reducing MAE if the true value is elevated.",
      "implementation_instructions": "1. Read history.csv and task.json as in parent. Compute target_lag_weeks. 2. If n >= 104: fit ExponentialSmoothing (trend='add', damped_trend=True, seasonal='add', seasonal_periods=52, initialization_method='estimated'). Get hw_forecast = fitted.forecast(target_lag_weeks)[-1]. 3. Compute seasonal_naive: find the observation closest to (target_end_date - 364 days). If within 21 days, seasonal_naive = that value; else seasonal_naive = None. 4. If seasonal_naive is not None and hw_forecast is finite: prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive. 5. If seasonal_naive is None: prediction = hw_forecast. 6. If n < 104 (HW not fit): use seasonal_naive if available, else mean(y). 7. Clip to max(0, prediction). Fallback: if any step fails, use seasonal_naive if available, else mean(y).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2024-11-02"],
        "expected": "prediction equals 0.6 * hw_forecast + 0.4 * 459, a strict convex combination of the HW forecast and the 2023-11-25 value (459), so prediction < 459 when hw_forecast < 459 and prediction > hw_forecast when 459 > hw_forecast."
      }
    },
    {
      "title": "Recency-weighted multi-year seasonal lookup for long-lag",
      "hypothesis": "For long-lag origins (161-203 days) where n < 104 and HW cannot be fit, the parent's fallback uses a single observation closest to target-364d. With 83 rows spanning ~1.6 seasons, observations from the same calendar period in multiple years are available. A recency-weighted average across years reduces variance from a single noisy observation and captures inter-year level shifts.",
      "rationale": "In the long_lag fixed input (83 rows, 2022-10-01 to 2024-04-27), the target is 2024-11-16. The parent's fallback finds 2023-11-18=360. But the history also contains November 2022 data (around row 6-7, ~6 weeks after 2022-10-01). Using both years with exponential decay weighting (weight = exp(-0.5*k) for year offset k) gives a more stable estimate than a single point.",
      "implementation_instructions": "1. Read history.csv and task.json. Compute target_end_date. 2. For each year offset k = 1, 2, 3: compute anchor_date = target_end_date - k*364 days. Find all observations within ±21 days of anchor_date. For each, record (value, k). 3. If no observations found in any year: prediction = mean(y). 4. Otherwise: compute weights w_k = exp(-0.5 * k) for each found observation. prediction = sum(value * w_k) / sum(w_k). 5. Clip to max(0, prediction). Fallback: if computation fails, use the single closest observation to target-364d (parent behavior), else mean(y). This path is used when n < 104 (HW not applicable) or when HW fails.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"],
        "expected": "prediction is a recency-weighted average of the 2023-11-18 value (360, weight exp(-0.5)) and the November 2022 value (weight exp(-1.0)), so prediction is strictly between the two November values and closer to 360 than to the 2022 value."
      }
    }
  ]
}