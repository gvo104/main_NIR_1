{
  "directions": [
    {
      "title": "Trend-persistence-seasonal three-way blend",
      "hypothesis": "Adding the same-week-last-year value as a third equal-weight component anchors the forecast to the seasonal level, preventing under-prediction during rapid seasonal onset (e.g., fall acceleration). Expected to reduce MAE on short-lag origins where the 6-week trend captures an accelerating arc that the seasonal anchor corrects.",
      "rationale": "The short_lag case shows admissions accelerating from 287 to 2516 over five weeks, while the same-week-last-year value (2023-11-25, admissions=4387) is available in history but entirely discarded by the parent. The parent's R²-adaptive blend yields ~2815, well below the seasonal anchor, suggesting systematic under-prediction during fall onset.",
      "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. Short-lag branch (target_lag_days <= 21): (a) Fit 6-week linear trend as in parent, compute trend_pred by extrapolating to x_future = target_lag_days/7. (b) Find seasonal_anchor: anchor_ts = target_end_date - 364 days; find the observation in history closest to anchor_ts; if within 7 days, use its admissions value as seasonal_anchor; if no observation within 7 days, set seasonal_anchor = None. (c) If seasonal_anchor is not None: forecast = (trend_pred + last_obs + seasonal_anchor) / 3.0. (d) If seasonal_anchor is None (fallback): forecast = 0.5 * trend_pred + 0.5 * last_obs. (e) Clip to max(0, forecast). 4. Long-lag branch: unchanged from parent (multi-year seasonal mean). 5. Fallback for < 3 observations: use last_obs. 6. Ensure finite and nonnegative, write to prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2024-11-09"],
        "expected": "Forecast exceeds 3000 because the seasonal anchor (4387 at 2023-11-25) pulls the three-way blend above the parent's ~2815 trend-persistence value"
      }
    },
    {
      "title": "Fixed 50/50 trend-persistence blend",
      "hypothesis": "The R²-adaptive weight systematically over-weights the trend when R² is high (as during smooth accelerating arcs), pushing the forecast away from the more reliable persistence component. Reverting to a fixed 50/50 blend recovers the ~128 MAE improvement demonstrated by ancestor n018 over n038.",
      "rationale": "Ancestor n018 (fixed 50/50, MAE 5950.38) outperforms the parent n038 (R²-adaptive, MAE 6078.07) by 127.69 MAE points, directly demonstrating that the R²-adaptive mechanism is counterproductive on this dataset.",
      "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. Short-lag branch (target_lag_days <= 21): (a) Take last min(6, len(df)) observations. (b) If fewer than 3, use last_obs directly. (c) Fit y = a + b*x via np.polyfit with x = [-(n-1), ..., -1, 0]. (d) Extrapolate to x_future = target_lag_days/7 to get trend_pred. (e) Set forecast = 0.5 * trend_pred + 0.5 * last_obs (fixed 50/50, no R² computation needed). (f) Clip to max(0, forecast). 4. Long-lag branch: unchanged from parent (multi-year seasonal mean with 4-day tolerance, fallback to median). 5. Ensure finite and nonnegative, write to prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Forecast is approximately 2746 (0.5*2975 + 0.5*2516) and strictly less than the parent's R²-adaptive forecast of ~2815, confirming the lower trend weight"
      }
    }
  ]
}