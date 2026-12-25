{
  "directions": [
    {
      "title": "Seasonal-current blend for long-lag origins",
      "hypothesis": "For long-lag origins (>28 days), the 52-weeks-ago value is biased when the current season intensity differs from last year's. Blending the seasonal value (60%) with the current season's recent level (40%) reduces this bias. Expected effect: MAE reduction on the 7 long-lag origins (20% of total), where the unadjusted seasonal value may over- or under-forecast relative to the actual target.",
      "rationale": "In the long_lag fixed input, the 52-weeks-ago value (2023-11-18) is 360 while the current season's recent observations (spring 2024) average ~158. A pure seasonal forecast of 360 assumes the 2024-25 season will match 2023-24 intensity, but the current season's level suggests a different trajectory. A 60/40 blend gives ~279, a more conservative estimate between the two signals.",
      "implementation_instructions": "Steps: (1) Read task.json and history.csv as in parent. (2) Compute target_lag_days = (target_end_date - last_obs_date).days. (3) If target_lag_days <= 28: use parent's persistence logic unchanged. (4) If target_lag_days > 28: (a) Find seasonal_val using parent's 52-weeks-ago logic (closest row to target_end_date - 364 days, within 14 days; fallback to mean of nearest rows on either side; if <53 rows use day-of-year matching). (b) Compute current_level = mean of last min(4, len(df)) observations. (c) prediction = 0.6 * seasonal_val + 0.4 * current_level. Fallback: if seasonal_val cannot be determined (no matching row), use current_level alone. If current_level has fewer than 1 valid observation, use seasonal_val alone. Enforce nonnegative and finite as in parent.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2023-11-18"],
        "expected": "Long-lag branch activates (lag=203>28). seasonal_val=360 (from 2023-11-18), current_level=mean(178,154,151,150)=158.25. prediction=0.6*360+0.4*158.25=279.3, which is strictly between 158 and 360."
      }
    },
    {
      "title": "Trend-aware persistence for short-lag origins",
      "hypothesis": "Pure persistence discards the direction of recent change. When the last three observations show a consistent trend (both consecutive differences same sign and magnitude >10), extrapolating the last step captures momentum. Expected effect: small MAE reduction on short-lag origins during periods of consistent rise or fall, with no change when no clear trend exists (preserving parent's behavior).",
      "rationale": "The parent's persistence (n010, MAE 516.03) is only ~10 points better than the all-persistence baseline (n000, 525.77), indicating the short-lag component is near its ceiling for pure level-based forecasting. The discarded signal is the trend direction: if admissions are consistently rising or falling over 2+ weeks, the next value is likely to continue that direction rather than stay flat.",
      "implementation_instructions": "Steps: (1) Read task.json and history.csv as in parent. (2) Compute target_lag_days. (3) If target_lag_days <= 28: (a) If len(df) >= 3: compute d1 = obs[-2] - obs[-3], d2 = obs[-1] - obs[-2]. If sign(d1) == sign(d2) and abs(d1) > 10 and abs(d2) > 10: prediction = obs[-1] + d2 (extrapolate last step). Else: prediction = obs[-1] (persistence, same as parent). (b) If len(df) < 3: prediction = mean of available observations (fallback). (4) If target_lag_days > 28: use parent's seasonal logic unchanged. Fallback: if any observation is NaN, skip it and use remaining; if fewer than 2 valid recent observations, use mean of all available. Enforce nonnegative and finite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Short-lag branch (lag=14). Last 3 values: 142, 89, 130. d1=89-130=-41, d2=142-89=+53. Signs differ, so no trend detected. Falls to persistence: prediction=142 (same as parent)."
      }
    }
  ]
}