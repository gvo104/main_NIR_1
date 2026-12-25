{
  "directions": [
    {
      "title": "Seasonal momentum for short-lag",
      "hypothesis": "The last observed value (persistence) captures current level but discards the expected seasonal acceleration. Scaling it by last year's week-over-week growth rate at this point in the season projects the trajectory forward. Expected to reduce MAE on the 28 short-lag origins where admissions are ramping (e.g., 15→55 in the check case) and the raw last value underestimates the target.",
      "rationale": "In the short_lag case, the last 6 weeks show 7→0→5→7→15→55, a clear upward trend. The seasonal reference at the target week (2023-11-25) is 178 while the seasonal reference at the last-obs week (2023-11-11) is 88, giving a growth factor of ~2.0. Pure persistence (55) likely underestimates the target; the seasonal momentum forecast (~111) better reflects the expected acceleration.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28 (short-lag branch): a) Compute ref_target = target_end_date - 364 days; find the history row closest to ref_target within ±14 days → seasonal_target. b) Compute ref_last = last_obs_date - 364 days; find the history row closest to ref_last within ±14 days → seasonal_last. c) If both found and seasonal_last > 0: growth = seasonal_target / seasonal_last; forecast = last_value * growth. d) Fallback: if either seasonal reference is missing or seasonal_last == 0, use persistence (last_value). 4. If lag_days > 28 (long-lag branch): keep the parent's annual analogue logic unchanged (ref_date = target_end_date - 364 days, closest row within ±14 days, fallback to month median, then overall median). 5. Clip to [0, inf], ensure finite, write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "forecast ≈ 55 × (178/88) ≈ 111, which is strictly between the persistence value (55) and the seasonal target (178)"
      }
    },
    {
      "title": "Geometric-mean blend of persistence and seasonal for short-lag",
      "hypothesis": "The geometric mean of the last observed value and the same-week-last-year reference balances the current level with the seasonal expectation without requiring a second seasonal reference. It dampens both over-persistence (when the season is still building) and over-reliance on last year (when the current season is weaker). Expected to reduce MAE on short-lag origins where the last value and the seasonal reference diverge significantly.",
      "rationale": "In the short_lag case, persistence gives 55 and the seasonal reference (2023-11-25) gives 178. The geometric mean sqrt(55×178) ≈ 99 sits between them and is robust to the ratio being extreme. Unlike seasonal momentum, this only needs one seasonal lookup, making it more robust to missing data in the prior year.",
      "implementation_instructions": "1. Read task.json and history.csv. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28 (short-lag branch): a) Compute ref_date = target_end_date - 364 days; find the history row closest to ref_date within ±14 days → seasonal_ref. b) If seasonal_ref is found and seasonal_ref >= 0: forecast = sqrt(last_value * seasonal_ref). c) Fallback: if seasonal_ref is not found or is 0, use persistence (last_value). 4. If lag_days > 28 (long-lag branch): keep the parent's annual analogue logic unchanged. 5. Clip to [0, inf], ensure finite, write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25"],
        "expected": "forecast = sqrt(55 × 178) ≈ 99, which is between persistence (55) and the raw seasonal reference (178)"
      }
    }
  ]
}