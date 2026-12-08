{
  "directions": [
    {
      "title": "Smoothed multi-observation seasonal ratio",
      "hypothesis": "Averaging the year-over-year ratio over the last 3 observations reduces estimation noise compared to the parent's single-observation ratio, yielding lower MAE on the 28 short-lag origins where weekly flu data exhibits high week-to-week variability around a smooth seasonal curve.",
      "rationale": "In the short_lag case the last three observations (1070, 1440, 2516 on 2024-10-26 through 2024-11-09) show a steep rise; the parent uses only the final value (2516) to form the ratio, which amplifies any single-week anomaly. The calendar_rows confirm 2023-11-11 = 2776 is available as a 52-week-prior anchor, so all three ratios are computable.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute h = (target_end_date - last_obs_date).days / 7.0. If h <= 4 (short-lag): (1) For each of the last 3 observations (or fewer if history is shorter), compute its 52-week-prior reference date (obs_date - 364 days) and find the nearest observation within ±14 days using the same find_nearest_value helper. (2) For each pair where both the observation and its reference are found and reference > 0, compute ratio_i = obs_i / ref_i. (3) If at least 2 ratios are available, compute mean_ratio = mean(ratios) and clip to [0.5, 2.0]. If only 1 ratio is available, use it directly (reduces to parent). If 0 ratios are available, fall back to pure S_target. (4) Compute S_target as in the parent (nearest observation to target_end_date - 364 days, ±14 then ±28). Prediction = S_target * clipped_mean_ratio. If S_target is None, use the parent's month-mean fallback. If h > 4 (long-lag), use the parent's logic unchanged (pure S_target). Fallback for zero denominators: skip any ratio where the 52-week-prior reference is 0 or not found.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Prediction equals S_target * clip(mean(r1,r2,r3), 0.5, 2.0) where r_i = obs_i / nearest_52wk_prior(obs_i); since all three recent values are rising sharply relative to their prior-year references, the clipped mean ratio exceeds 1.0, so prediction > S_target (≈4387 from 2023-11-25)."
      }
    },
    {
      "title": "Season-peak intensity ratio for long-lag",
      "hypothesis": "For the 7 long-lag origins (161–203 days), the parent's pure seasonal naive ignores the current season's overall intensity. Using the ratio of the most recent season's peak to the prior season's peak as a multiplier on S_target captures whether the current flu season is running stronger or weaker overall, which is informative even when the last observation is months away from the target.",
      "rationale": "In the long_lag case the last observation is 2024-04-27 (2337) and the target is 2024-11-16. The 2023-2024 season peaked at 5911 (2024-03-23), a very strong season. The prior 2022-2023 season's peak is available in the 83-row history (spanning 2022-10-01 onward). The calendar_rows confirm 2023-11-18 = 3422 as the S_target anchor, so the mechanism has all needed inputs.",
      "implementation_instructions": "Read task.json and history.csv. Compute h = (target_end_date - last_obs_date).days / 7.0. If h > 4 (long-lag): (1) Identify the most recent completed season window as the last 26 weeks of available data ending at or before the last observation date. Find peak_recent = max admissions in that window. (2) Identify the prior season window as the 26 weeks immediately before the most recent window. Find peak_prior = max admissions in that window. If the prior window has fewer than 4 observations, extend backward until at least 4 are found or data is exhausted. (3) If peak_prior > 0, compute season_ratio = peak_recent / peak_prior, clipped to [0.3, 3.0]. (4) Compute S_target as in the parent (nearest to target_end_date - 364 days, ±14 then ±28). (5) Prediction = S_target * season_ratio. If S_target is None, use month-mean fallback. If peak_prior is 0 or not found, fall back to pure S_target. If h <= 4 (short-lag), use the parent's logic unchanged. Fallback: if either peak window has zero observations, use pure S_target.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-03-23", "2023-11-18", "2024-04-27"],
        "expected": "Prediction equals S_target * clip(peak_recent/peak_prior, 0.3, 3.0); S_target ≈ 3422 (from 2023-11-18); peak_recent = 5911 (2024-03-23); since the 2023-24 season was stronger than 2022-23, season_ratio > 1, so prediction > 3422."
      }
    }
  ]
}