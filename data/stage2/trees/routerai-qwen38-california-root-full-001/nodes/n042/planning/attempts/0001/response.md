{
  "directions": [
    {
      "title": "Pure last-week persistence for short-lag",
      "hypothesis": "At 14-day lag the last published observation is the best single predictor of the target week; blending with the recent mean introduces negative bias when the last value is already near the truth. Expected effect: recover the ~76 MAE points lost by the parent's 0.7/0.3 blend, returning overall MAE toward n020's 517.28.",
      "rationale": "n020 (pure last-week persistence, MAE 517.28) outperformed n042 (0.7*last + 0.3*mean4, MAE 593.31) by 76.03 points across all 35 origins while sharing the identical long-lag branch, isolating the short-lag blend as the sole source of degradation.",
      "implementation_instructions": "Read task.json for target_end_date and history.csv. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: prediction = last observation's admissions value directly (no blending). Fallback: if n==0 write 0. If lag_days > 28: retain the parent's level-adjusted seasonal index logic unchanged (prior_target_date = target_end_date - 364d; find closest observation within 21d as py_target_val; compute py_median over ±182d window; compute current_median over all history; prediction = py_target_val * (current_median/py_median) if all denominators > 0 and window >= 4 obs, else py_target_val if available, else current_median, else 0). Clamp to [0, inf]. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Short-lag branch taken (lag=14<=28); prediction equals 142 (the last observation on 2024-11-09), not the parent's 131.725."
      }
    },
    {
      "title": "Unscaled prior-year seasonal value for long-lag",
      "hypothesis": "The median-ratio level adjustment is circular: current_median includes prior-year observations that also appear in py_median, so the ratio does not cleanly measure relative season intensity. Using the raw prior-year same-week value avoids this bias. Expected effect: reduce long-lag MAE (currently ~897) by eliminating systematic over- or under-scaling.",
      "rationale": "In the long_lag case (target 2024-11-16, history ends 2024-04-27), the prior-year anchor 2023-11-18=360 sits in a window whose median overlaps heavily with the overall history median, making the scaling ratio near 1 or biased by which season dominates the 83-row history.",
      "implementation_instructions": "Read task.json and history.csv as before. If lag_days <= 28: prediction = last observation value (pure persistence). If lag_days > 28: compute prior_target_date = target_end_date - timedelta(days=364). Find the observation with date closest to prior_target_date. If within 21 days, set prediction = that observation's admissions value directly (no ratio scaling). Fallback chain: if no observation within 21d, use median of all observations; if history empty, write 0. Clamp to [0, inf]. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"],
        "expected": "Long-lag branch taken (lag=203>28); prior_target_date=2023-11-16, closest obs is 2023-11-18 (2 days away, within 21d); prediction equals 360 without any ratio scaling."
      }
    }
  ]
}