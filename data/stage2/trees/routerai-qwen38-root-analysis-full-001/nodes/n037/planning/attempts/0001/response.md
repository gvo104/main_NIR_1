{
  "directions": [
    {
      "title": "Lag-adaptive blend of seasonal ratio and persistence",
      "hypothesis": "The parent's pure seasonal ratio (MAE 6638) is worse than the persistence baseline (MAE 6333) and n007 (MAE 6252), indicating the ratio introduces net error. Blending the seasonal-ratio prediction with the last observation's value, weighted by lag distance, preserves seasonal information when reliable (short lag) and defers to persistence when the seasonal reference is distant and uncertain (long lag). Expected effect: MAE improvement of 200-400 over the parent, approaching or beating n007.",
      "rationale": "The persistence baseline n000 achieves MAE 6332.71, which is 306 points better than the parent's 6638.43. The parent's seasonal ratio mechanism, despite being theoretically motivated, adds more error than it removes across the 35 origins. The 28 short-lag origins (14-day lag) should benefit from seasonal information, while the 7 long-lag origins (161-203 days) likely suffer from noisy or biased seasonal references computed from sparse prior-year data.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute h = (target_end_date - last_obs_date).days / 7.0. Compute S_target via find_nearest_value at target_end_date - 364 days (±14 then ±28). Compute S_recent via find_nearest_value at last_obs_date - 364 days (±14 then ±28). If both S_target > 0 and S_recent > 0: raw_ratio = last_obs_value / S_recent, clipped to [0.3, 3.0]. seasonal_pred = S_target * raw_ratio. Determine alpha: if h <= 2, alpha = 1.0; elif h <= 4, alpha = 0.75; elif h <= 8, alpha = 0.5; else alpha = 0.3. prediction = alpha * seasonal_pred + (1 - alpha) * last_obs_value. Fallbacks: if S_target not found or zero, use persistence (last_obs_value). If S_recent not found or zero, use persistence. If len(df) == 0, prediction = 0. Ensure finite nonnegative output. Required inputs: history.csv, task.json. No learned components; deterministic arithmetic only.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "h = (2024-11-23 - 2024-11-09)/7 = 2.0, so alpha = 1.0. S_target = 4387 (2023-11-25), S_recent = 2776 (2023-11-11). ratio = 2516/2776 ≈ 0.906, clipped stays 0.906. seasonal_pred = 4387*0.906 ≈ 3975. prediction = 1.0*3975 + 0.0*2516 ≈ 3975. Branch: alpha=1.0, pure seasonal ratio output."
      }
    },
    {
      "title": "Single last-obs ratio with widened clip for long-lag",
      "hypothesis": "The parent's 6-week mean ratio for long-lag origins averages ratios computed at different seasonal positions (early rise through peak to decline), where early-season observations have small denominators that inflate individual ratios. This produces a biased mean that overestimates the target-week intensity. Using only the last observation's ratio (which is at the most similar seasonal position to the target given the ~29-week gap) with a wider clip [0.3, 3.0] preserves the true season-intensity signal without dilution. Expected effect: reduced long-lag MAE by 500-1500 per origin on the 7 long-lag origins.",
      "rationale": "The parent (n037, MAE 6638) is worse than n007 (MAE 6252) which uses a single-observation ratio. The parent's only structural change from n007 for long-lag is the 6-week averaging, and this change degraded performance. The long_lag case shows the last observation (2024-04-27, value 2337) has a ratio of 2337/909 ≈ 2.57 vs prior year (2023-04-29, value 909), which the parent clips to 2.0, losing 22% of the intensity signal.",
      "implementation_instructions": "Read task.json and history.csv. Compute h = (target_end_date - last_obs_date).days / 7.0. Compute S_target via find_nearest_value at target_end_date - 364 days (±14 then ±28). Compute S_recent via find_nearest_value at last_obs_date - 364 days (±14 then ±28). If both S_target > 0 and S_recent > 0: ratio = last_obs_value / S_recent, clipped to [0.3, 3.0]. prediction = S_target * ratio. This applies uniformly to both short-lag and long-lag origins (no branching on h). Fallbacks: if S_target not found or zero, fall back to mean of observations in target month ± 1 month, else overall mean. If S_recent not found or zero, use S_target directly (pure seasonal naive). If len(df) == 0, prediction = 0. Ensure finite nonnegative output. Required inputs: history.csv, task.json. No learned components.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "S_target = 3422 (2023-11-18). S_recent = 909 (2023-04-29). ratio = 2337/909 ≈ 2.57. Clip [0.3, 3.0] does not bind. prediction = 3422 * 2.57 ≈ 8795. Branch: single-ratio path, clip not applied, prediction > 6844 (parent's clipped value of 3422*2.0)."
      }
    }
  ]
}