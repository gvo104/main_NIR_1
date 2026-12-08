{
  "directions": [
    {
      "title": "Damped trend extrapolation for short-lag origins",
      "hypothesis": "For the 28 short-lag origins (14-day gap), the last 4-6 observations often show a clear directional trend (uptick or decline in influenza season). Pure persistence ignores this momentum. A damped linear trend extrapolated one week forward will reduce MAE on short-lag origins by tracking the recent slope, especially during rapid seasonal ramps where the next week is systematically higher or lower than the last observed week.",
      "rationale": "In the short_lag fixed input, the last six values are 287, 261, 548, 1070, 1440, 2516 — a steep uptrend where the last value (2516) is clearly below the trajectory. Persistence at 2516 would under-predict the target week (2024-11-23) if the seasonal ramp continues. The parent discards all trend information for short-lag origins, using only the single last observation.",
      "implementation_instructions": "1. Read task.json and history.csv as in parent. Filter to date <= min(issue_date, target_end_date), finite admissions, sort by date. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 120 (short-lag branch): take the last min(6, n) observations. If n < 3, fall back to persistence (pred = last_val). Otherwise, fit an OLS line y = a + b*x where x = 0,1,2,...,k-1 (k = number of points used) and y = the admissions values. Compute steps = round(lag_days / 7). Extrapolated = a + b*(k-1+steps). Damped increment = 0.7 * b * steps. pred = last_val + damped_increment. If b <= 0 (non-positive slope), use persistence (pred = last_val). Clamp pred to >= 0. 4. If lag_days > 120 (long-lag branch): keep parent logic unchanged (50/50 blend of seasonal anchor and last_val). 5. Fallback: if any computation yields non-finite or negative, use last_val clamped to 0. Write round(pred, 2) to prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Prediction strictly greater than 2516 (last observed value) because the last 4+ values show a positive slope and the damped trend adds a positive increment to the persistence baseline."
      }
    },
    {
      "title": "Heavier seasonal-anchor weight for long-lag origins",
      "hypothesis": "For the 7 long-lag origins (161-203 day gap), the last observation is from a completely different season (e.g., April data predicting November). The parent's 50/50 blend gives equal weight to this out-of-season value, diluting the seasonal anchor. Raising the seasonal-anchor weight to 75% and reducing the last-observation weight to 25% better reflects that the prior-year same-period value is the more relevant level indicator, reducing MAE on long-lag origins.",
      "rationale": "In the long_lag fixed input, the last observation is 2337 (2024-04-27, late spring) while the seasonal anchor is 3422 (2023-11-18, same November period as target). The parent blends these 50/50 to get 2879.5. The April value is a noisy proxy for November level; the November value from last year is directly comparable. The ancestor n021 (MAE 6235.57) outperformed the parent (6276.29), suggesting the 50/50 blend introduced error on long-lag origins.",
      "implementation_instructions": "1. Read task.json and history.csv as in parent. Filter to date <= min(issue_date, target_end_date), finite admissions, sort by date. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 120 (short-lag branch): use persistence (pred = last_val), same as parent. 4. If lag_days > 120 (long-lag branch): compute target_52w_ago = target_end_date - 364 days. Find the observation nearest to target_52w_ago within a 14-day window (same as parent). If found, pred = 0.75 * seasonal_anchor + 0.25 * last_val. If not found, fall back to persistence (pred = last_val). 5. Fallback: if any value is non-finite or negative, use last_val clamped to 0. Write round(pred, 2) to prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-20"],
        "expected": "Prediction strictly greater than 2879.5 (the parent's 50/50 blend of 3422 and 2337) because the 75/25 weighting shifts the estimate toward the seasonal anchor 3422, yielding 0.75*3422 + 0.25*2337 = 3150.75."
      }
    }
  ]
}