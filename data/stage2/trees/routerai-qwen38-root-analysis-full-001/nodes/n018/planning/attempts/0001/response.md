{
  "directions": [
    {
      "title": "Same-season reference for long-lead forecasts",
      "hypothesis": "For origins where the last observation lags target_end_date by more than 28 days, the history still contains observations from the same calendar period last year. Using the nearest observation to (target_end_date - 364d) as the base prediction, optionally ratio-adjusted by the current-to-prior-year level, should substantially reduce error on the 7 long-lead origins compared to persistence on a stale spring value.",
      "rationale": "The long_lag fixed input has last observation 2024-04-27 (2337) but target 2024-11-16; the calendar_rows confirm 2023-11-18 exists with value 3422. The parent's long-lead branch returns last_val (2337), which is an April value used for a November target — a clear seasonal mismatch. The 7 long-lead origins (lags 161-203 days) likely dominate the parent's MAE.",
      "implementation_instructions": "1. Read history.csv and task.json as in parent. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 28: use the parent's short-lead logic unchanged (ratio-adjusted seasonal naive with 52-week reference and clipped scale). 4. If lag_days > 28 (long-lead branch): a. Compute t52 = target_end_date - 364 days. b. Find the nearest observation to t52 in history within 21 days. Call it y52. c. If found: compute l52 = last_date - 364 days, find nearest observation to l52 within 21 days (ylead). If ylead exists and ylead > 0, scale = clip(last_val / ylead, 0.5, 2.0), prediction = y52 * scale. If ylead not found, prediction = y52. d. If y52 not found (no observation within 21 days of t52): prediction = last_val (fallback to persistence). 5. Clamp to max(0, prediction). Write to ./working/prediction.json. Fallback: if history is empty, write 0.0. If no observation within 21 days of t52, fall back to last_val.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2024-03-23"],
        "expected": "The forecast enters the long-lead branch (lag=203>28) and uses the observation at 2023-11-18 (3422) as the seasonal base rather than last_val (2337). Prediction should be in the range [2500, 4500], clearly above the parent's output of 2337."
      }
    },
    {
      "title": "Median-smoothed ratio numerator for short-lead",
      "hypothesis": "The single last observation can be noisy relative to the season's trajectory. Replacing the ratio numerator (last_val) with the median of the last 3 observations yields a more stable level estimate, reducing variance in the scale factor and improving MAE on short-lead origins where the final week is an outlier relative to the recent trend.",
      "rationale": "In the short_lag case, the last 3 values are 1070, 1440, 2516 (median=1440) versus last_val=2516. The single-point ratio is 2516/2776=0.906, but the median-based ratio would be 1440/2776=0.519 (clipped to 0.5). The rapidly rising trend means the last value overstates the 'current level' relative to the recent 3-week average, causing the scale to be too high and the forecast to overshoot.",
      "implementation_instructions": "1. Read history.csv and task.json. 2. Compute lag_days as in parent. 3. If lag_days <= 28 (short-lead): a. Find y52 (nearest obs to target_end_date - 364d within 14 days) and ylead (nearest obs to last_date - 364d within 14 days) as in parent. b. Compute num = median of the last min(3, n) observations. c. If y52 and ylead exist and ylead > 0: scale = clip(num / ylead, 0.5, 2.0); prediction = y52 * scale. d. Otherwise: prediction = last_val. 4. If lag_days > 28: prediction = last_val (unchanged from parent). 5. Clamp to max(0, prediction). Write to ./working/prediction.json. Fallback: if n < 3, use last_val as the median. If ylead <= 0 or not found, fall back to last_val.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"],
        "expected": "The median of the last 3 values (1070, 1440, 2516) is 1440. The ratio becomes 1440/2776 = 0.519, clipped to 0.5. Prediction = 4387 * 0.5 = 2193.5, which is lower than the parent's ~3975, reflecting a more conservative level estimate during a rapidly rising season."
      }
    }
  ]
}