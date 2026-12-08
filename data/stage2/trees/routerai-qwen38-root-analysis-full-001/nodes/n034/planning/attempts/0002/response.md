{
  "directions": [
    {
      "title": "Season-intensity-adjusted seasonal naive for long-lag origins",
      "hypothesis": "For long-lag origins (h>4), the current flu season's peak-to-last-year-peak ratio captures overall season intensity that persists into the target week. Multiplying S_target by this clipped intensity ratio should reduce error on the 7 long-lag origins where the parent uses unadjusted S_target, which ignores that the 2024 season is running stronger than 2023.",
      "rationale": "The long_lag case shows the current season peaked at 5911 (2024-03-23) while the seasonal reference for the target is 3422 (2023-11-18). The parent predicts exactly 3422, discarding the evidence that the 2024 season is substantially stronger than 2023, which likely inflates MAE on all 7 long-lag origins.",
      "implementation_instructions": "Steps: 1) Load history.csv and task.json as in parent. 2) Compute h = (target_end_date - last_obs_date).days / 7.0. 3) If h > 4 (long-lag): a) Find S_target via nearest observation within ±14 days of (target_end_date - 364d), expanding to ±28d if needed. b) Define current season window: from (last_obs_date - 182d) to last_obs_date. Find current_peak = max admissions in this window. c) Define last-year window: from (last_obs_date - 364d - 182d) to (last_obs_date - 364d). Find last_year_peak = max admissions in this window. d) If both peaks found and last_year_peak > 0: intensity = clip(current_peak / last_year_peak, 0.5, 2.0); prediction = S_target * intensity. e) If either peak not found or last_year_peak == 0: prediction = S_target (fallback to parent). 4) If h <= 4 (short-lag): use parent's logic unchanged (single most-recent YoY ratio with clip [0.3, 3.0]). 5) Ensure prediction is finite and nonnegative. Fallbacks: if S_target not found at all, use overall mean of admissions. Required inputs: history.csv, task.json only.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-03-23", "2024-04-27", "2023-11-18"],
        "expected": "Prediction should exceed 3422 (S_target) because current season peak (5911 at 2024-03-23) exceeds last year's peak in the corresponding window, yielding prediction = 3422 * clip(5911/last_year_peak, 0.5, 2.0) > 3422."
      }
    },
    {
      "title": "Momentum-damped seasonal ratio for short-lag origins",
      "hypothesis": "The ratio of consecutive YoY ratios (momentum) captures whether the current season is accelerating or decelerating relative to last year at the same phase. A damped momentum adjustment to the single-ratio prediction should reduce MAE on the 28 short-lag origins by correcting for phases where the season is strengthening faster than last year.",
      "rationale": "The short_lag case shows recent values 1440→2516 (74% week-over-week growth) while the YoY ratio is only 0.906, indicating the current season is accelerating relative to last year's pace. The parent's single ratio (0.906) under-predicts because it does not account for this relative acceleration.",
      "implementation_instructions": "Steps: 1) Load history.csv and task.json. 2) Compute h as in parent. 3) If h <= 4 (short-lag): a) Find S_target as in parent (nearest ±14d of target_end_date - 364d). b) Compute ratio_1 = last_obs / ref_1 where ref_1 = nearest obs within ±14d of (last_obs_date - 364d). c) Compute ratio_2 = second_last_obs / ref_2 where ref_2 = nearest obs within ±14d of (second_last_obs_date - 364d). d) If both ratios valid and ratio_2 > 0: momentum = ratio_1 / ratio_2; damped = momentum ** 0.3; adjusted_ratio = ratio_1 * damped; prediction = S_target * clip(adjusted_ratio, 0.3, 3.0). e) If ratio_2 not available or zero: prediction = S_target * clip(ratio_1, 0.3, 3.0) (parent fallback). 4) If h > 4: use parent's S_target logic. 5) Ensure finite nonnegative. Fallbacks: if S_target not found, use month-mean then overall mean. If ref_1 not found or zero, use S_target directly. Required inputs: history.csv, task.json only.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"],
        "expected": "Prediction should exceed the parent's 3975 (=4387*0.906) because momentum = ratio_1/ratio_2 > 1 (season accelerating vs last year), so adjusted_ratio > 0.906 and prediction = 4387 * clip(adjusted_ratio, 0.3, 3.0) > 3975."
      }
    }
  ]
}