{
  "directions": [
    {
      "title": "R²-Adaptive Trend-Seasonal Blend Weight",
      "hypothesis": "The fixed 0.5/0.5 blend is suboptimal when trend quality varies across origins. Using R² of the OLS fit as the trend weight (clipped to [0.1, 0.9]) allocates more forecast mass to the component with stronger explanatory power. When the recent 6-week pattern is highly linear (high R²), the trend extrapolation is more reliable; when it is noisy (low R²), the seasonal ratio carries more signal. Expected effect: modest MAE reduction on the 28 short-lag origins where trend quality varies week to week.",
      "rationale": "On the short_lag fixed input, the last 6 values [7,0,5,7,15,55] yield an OLS R² of ≈0.57, meaning the linear trend explains only moderate variance. The parent assigns equal weight regardless, but a data-driven weight (w_trend≈0.57) shifts the forecast from 77.3 toward the trend component (43.5), giving ≈72.4. This is a principled refinement: the same mechanism, better-calibrated weight.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute gap_days, seasonal analogues, and seasonal_usable exactly as the parent. For gap_days <= 21: (1) Select last n=min(6,len(df)) observations. (2) Fit OLS: compute x_mean, y_mean, Sxx, Sxy, slope b, intercept a. (3) Compute R² = 1 - SS_res/SS_tot where SS_res = sum((y_i - (a+b*x_i))²) and SS_tot = sum((y_i - y_mean)²). If SS_tot == 0, set R²=0. (4) Set w_trend = clip(R², 0.1, 0.9). (5) Compute seasonal_ratio_forecast as in parent (last_obs * ratio, fallback last_obs). (6) Compute trend_extrapolation = a + b * ((n-1) + week_offset) as in parent. (7) forecast = w_trend * trend_extrapolation + (1-w_trend) * seasonal_ratio_forecast. Fallback: if n < 3, set w_trend=0 and use seasonal_ratio_forecast directly. For gap_days 22-60 and >60, keep parent logic unchanged. Clip to nonnegative, check finiteness, write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "OLS R² on last 6 values [7,0,5,7,15,55] is ≈0.57 > 0.5, so w_trend ≈ 0.57 > 0.5; forecast ≈ 0.57*43.5 + 0.43*111 ≈ 72, which is less than the parent's 77.3 but greater than the pure trend value 43.5."
      }
    },
    {
      "title": "Theil-Sen Robust Trend with Seasonal Ratio",
      "hypothesis": "OLS is sensitive to individual outliers in the 6-week window; a single spike (e.g., 55 in the short_lag case) inflates the slope and the extrapolation. The Theil-Sen median-of-pairwise-slopes estimator is robust to up to ~29% outliers and gives a more conservative, stable trend. Expected effect: reduced over-extrapolation on short-lag origins where the last 1-2 weeks contain a sharp spike that is unlikely to sustain linearly.",
      "rationale": "On the short_lag fixed input, the last 6 values [7,0,5,7,15,55] give OLS slope 8.19 (extrapolation 43.5) but Theil-Sen median slope 5 (extrapolation 25). The OLS slope is pulled upward by the 55 spike relative to the earlier low values. The Theil-Sen estimate better represents the central tendency of the recent trajectory, yielding a forecast of 0.5*25 + 0.5*111 = 68 versus the parent's 77.3.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute gap_days, seasonal analogues, and seasonal_usable exactly as the parent. For gap_days <= 21: (1) Select last n=min(8, len(df)) observations. (2) If n < 3, set trend_extrapolation = last_obs. Otherwise: compute all C(n,2) pairwise slopes s_ij = (y_j - y_i)/(x_j - x_i) where x = 0..n-1. Set slope = median of all s_ij. Set intercept = median of (y_i - slope*x_i) for i=0..n-1. Compute week_offset = gap_days/7.0. trend_extrapolation = intercept + slope * ((n-1) + week_offset). (3) Compute seasonal_ratio_forecast as in parent. (4) forecast = 0.5 * trend_extrapolation + 0.5 * seasonal_ratio_forecast. Fallback: if n < 3, use seasonal_ratio_forecast directly. For gap_days 22-60 and >60, keep parent logic unchanged. Clip to nonnegative, check finiteness, write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-10-19", "2024-10-12"],
        "expected": "Theil-Sen median slope on last 6 values [7,0,5,7,15,55] is 5 (median of 15 pairwise slopes); intercept = -5; extrapolation at x=6 gives 25; forecast = 0.5*25 + 0.5*111 = 68, which is less than the parent's 77.3 and less than the OLS-based trend component (43.5)."
      }
    }
  ]
}