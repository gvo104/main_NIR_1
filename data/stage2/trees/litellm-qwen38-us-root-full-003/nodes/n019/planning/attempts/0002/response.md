{
  "directions": [
    {
      "title": "Two-week smoothed ratio numerator",
      "hypothesis": "Replacing the single last observation in the ratio numerator with a 0.6/0.4 weighted average of the last two observations reduces single-week noise in the ratio estimate. During rapid epidemic growth (as in the short_lag case where admissions jump 1440→2516), the last week alone overstates the ratio, inflating the forecast. Smoothing should lower MAE on the 28 short-lag origins by producing a more representative intensity estimate.",
      "rationale": "The short_lag recent rows show 1070→1440→2516 over three consecutive weeks. The parent's ratio uses only 2516, giving ratio=2516/2776≈0.906. The prior week 1440 is substantially lower, suggesting the last week may partially reflect a spike rather than a stable new level. A smoothed numerator (0.6*2516+0.4*1440=2085.6) yields ratio≈0.751, a more conservative and potentially more accurate estimate.",
      "implementation_instructions": "In the short-lag branch (target_lag_days<=21): (1) If len(df)>=2, compute smoothed_num = 0.6*df['admissions'].iloc[-1] + 0.4*df['admissions'].iloc[-2]. Otherwise smoothed_num = last_obs. (2) Compute seasonal_mean_last and seasonal_mean_target exactly as in the parent. (3) If both seasonal means are valid (>0), ratio = smoothed_num / seasonal_mean_last; forecast = ratio * seasonal_mean_target. (4) Fallback: if seasonal_mean_last is None or 0, or seasonal_mean_target is None or 0, use smoothed_num as the forecast. (5) Clip to max(0, forecast). Long-lag branch unchanged from parent.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "Forecast should equal (0.6*2516+0.4*1440)/2776*4387 ≈ 3296, which is lower than the parent's ~3976, confirming the smoothing pulled the ratio toward the prior week's lower value."
      }
    },
    {
      "title": "Ratio trend extrapolation for short-lag",
      "hypothesis": "The ratio of each observation to its same-calendar-week historical mean captures the epidemic's relative intensity. During growth or decline, this ratio follows a trend. Extrapolating the ratio trend (fitted over the last 2-4 weeks) to the target week captures acceleration that a single-point ratio misses, improving forecasts when the epidemic trajectory is non-stationary.",
      "rationale": "The short_lag case shows admissions accelerating (287→261→548→1070→1440→2516). The ratio for the last week is 2516/2776≈0.906. Earlier weeks with lower absolute values relative to their (likely lower) seasonal norms may have had ratios closer to 1.0 or above, suggesting the ratio trend is decreasing (epidemic growing faster than seasonal norm implies) or the ratio is rising. Either way, a trend-based extrapolation uses more information than a single point.",
      "implementation_instructions": "In the short-lag branch: (1) For each of the last up to 4 weeks (t = -1, -2, -3, -4 from last_obs_date), compute ratio_t = obs_t / seasonal_mean_t using the same compute_seasonal_mean function. Collect only weeks where seasonal_mean_t is not None and >0. (2) If at least 2 valid ratios exist, assign time indices 0,1,...,n-1 to them (oldest to newest) and fit a linear regression (np.polyfit degree 1). Extrapolate to time index n (one step beyond the last observed ratio). forecast = extrapolated_ratio * seasonal_mean_target. (3) If fewer than 2 valid ratios, fall back to the parent's single-ratio method (last_obs / seasonal_mean_last * seasonal_mean_target). (4) If seasonal_mean_target is None or 0, fall back to last_obs. (5) Clip to max(0, forecast). Long-lag branch unchanged.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "The method should compute at least 2 valid ratios (for weeks 2024-11-02 and 2024-11-09), fit a linear trend, and extrapolate one step forward. The extrapolated ratio should differ from the single-point ratio of 0.906, and the forecast should equal extrapolated_ratio * 4387 (the target seasonal mean)."
      }
    }
  ]
}