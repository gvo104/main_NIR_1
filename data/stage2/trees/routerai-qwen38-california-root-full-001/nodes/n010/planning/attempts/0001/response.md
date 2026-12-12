{
  "directions": [
    {
      "title": "Seasonal-ratio short-lag with persistence fallback",
      "hypothesis": "When the prior-year week-over-week ratio is available and the target is in the ramp-up phase (ratio > 1), scaling the last observation by that ratio captures the epidemic trajectory better than persistence or averaging. Expected effect: reduces under-forecasting during rapid ramp-up weeks (Oct–Dec) where the parent's weighted average pulls the forecast below the last observation. For 28 short-lag origins, the ratio should be computable in most cases since history spans 83+ rows covering the prior year.",
      "rationale": "The parent's weighted average (0.6/0.25/0.15) scored 609.65 MAE, worse than pure persistence (n004, 516.03). In the short_lag fixed input, the last 6 values are 30,30,70,130,89,142 showing a clear upward ramp; the weighted average gives 127 while the last observation is 142. The prior-year calendar rows (2023-11-11:231, 2023-11-25:459) show a ratio of ~1.99, indicating the epidemic roughly doubled week-over-week at that point last year. Scaling the current level by this seasonal growth factor is a distinct mechanism from both persistence and averaging.",
      "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28: compute the prior-year reference dates. last_obs_py = last_obs_date - 364 days; target_py = target_end_date - 364 days. Find the observation nearest to last_obs_py (within 7 days, tie-break later) → val_py_last. Find the observation nearest to target_py (within 7 days, tie-break later) → val_py_target. If both found and val_py_last > 0: ratio = val_py_target / val_py_last; prediction = last_obs_val * ratio. If ratio > 5 or ratio < 0.2, fall back to persistence (last_obs_val). If either prior-year value not found or val_py_last == 0: fall back to persistence (last_obs_val). 4. If gap_days > 28: use prior-year same-week analogue as in parent (target_end_date - 364 days, nearest within 7 days, fallback to median within 28 days, then overall median). 5. Clip prediction to [0, inf]; if not finite, set to 0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Branch: gap=14<=28, prior-year values found (231 and 459), ratio=459/231≈1.99, prediction=142*1.99≈283 (not persistence 142, not weighted avg 127)"
      }
    },
    {
      "title": "Pure persistence short-lag with prior-year median-of-3 long-lag",
      "hypothesis": "Reverting short-lag to pure persistence (last observation) recovers the n004 advantage (516 vs 609.65). For long-lag, replacing the single nearest prior-year point with the median of up to 3 prior-year observations within 14 days of the candidate date reduces sensitivity to a single anomalous week while preserving the seasonal signal. Expected effect: short-lag MAE improves by ~94 points (back to n004 level); long-lag improves slightly by denoising the seasonal anchor.",
      "rationale": "n004 (persistence + prior-year nearest) achieved MAE 516.03, substantially better than the parent's 609.65. The weighted average introduced systematic under-forecasting during ramp-up. For long-lag, the single nearest prior-year point (e.g., 2023-11-18:360 in the long_lag case) can be noisy; the median of nearby weeks provides a more robust seasonal baseline without changing the core mechanism.",
      "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28: prediction = last_obs_val (pure persistence). If no observations: prediction = 0. 4. If gap_days > 28: cand = target_end_date - 364 days. Collect all observations within 14 days of cand (inclusive). If count >= 1: prediction = median of those admissions values. If count == 0: expand to 28 days; if still 0: use overall median of all admissions; if history empty: 0. 5. Clip to [0, inf]; if not finite, set to 0. Write to ./working/prediction.json. Fallback for zero denominators: not applicable (no division). Fallback for empty history: prediction = 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "Branch: gap=203>28, cand=2023-11-18, observations within 14 days of cand include 2023-11-18(360); if only one found, median=360; prediction=360 (same as parent's nearest-point result when only one candidate exists in window)"
      }
    }
  ]
}