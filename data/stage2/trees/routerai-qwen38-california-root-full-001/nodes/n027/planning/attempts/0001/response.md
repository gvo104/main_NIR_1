{
  "directions": [
    {
      "title": "Multi-week median ratio for short-lag",
      "hypothesis": "The single-point ratio (prior_target/prior_recent) is noisy because it depends on one prior-year observation. Computing the ratio from each of the last 4 recent weeks and taking the median reduces variance in the ratio estimate, lowering MAE on the 28 short-lag origins where most error accumulates.",
      "rationale": "The parent's ratio uses only one prior-year reference (nearest to last_obs-364). With 6 recent weeks available, individual prior-year observations can be noisy outliers; the median of 4+ ratios is more robust to such noise while preserving the seasonal trajectory signal that made n027 outperform persistence (471 vs 525).",
      "implementation_instructions": "1. Read history.csv and task.json as in parent. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28 (short-lag): a. target_cand = target_end_date - 364 days. b. prior_target_val = find_nearest_obs(df, target_cand). c. For each of the last min(4, len(df)) observations (dates d_i, values v_i): compute prior_i = find_nearest_obs(df, d_i - 364 days). If prior_i > 0, compute ratio_i = prior_target_val / prior_i. d. If at least 2 valid ratios exist: median_ratio = median(ratios). prediction = last_obs * median_ratio. e. If only 1 valid ratio: use it (same as parent). f. If 0 valid ratios (all prior_i == 0): prediction = last_obs (persistence fallback). 4. If gap_days > 28 (long-lag): use parent's window-mean logic unchanged (±14d, ±28d, median, 0). 5. Clamp to [0, inf). Write to ./working/prediction.json. Fallback: if df is empty, prediction=0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Enters short-lag branch (gap=14<=28); computes ratios from >=2 of these recent weeks against their prior-year counterparts; prediction = 142 * median_ratio, finite and > 0"
      }
    },
    {
      "title": "Blend ratio-scaled with prior-year window mean",
      "hypothesis": "When the seasonal ratio is extreme (prior_recent_val small relative to prior_target_val), the ratio-scaled prediction overshoots. Blending 70% ratio-scaled with 30% prior-year target window mean provides a stabilizing anchor at the prior-year absolute level, reducing over-prediction on short-lag origins where the season ramps up sharply.",
      "rationale": "The parent's pure multiplicative approach (last_obs * ratio) has no absolute-level constraint. On the short_lag case, ratio=459/231≈1.99 is moderate, but on other origins where prior_recent_val is very small the ratio can exceed 3-5, producing implausibly high forecasts. The prior-year window mean (already computed in the long-lag branch) provides a natural anchor at the expected seasonal level.",
      "implementation_instructions": "1. Read history.csv and task.json as in parent. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28 (short-lag): a. target_cand = target_end_date - 364 days. b. prior_target_val = find_nearest_obs(df, target_cand). c. recent_cand = last_obs_date - 364 days. d. prior_recent_val = find_nearest_obs(df, recent_cand). e. If prior_recent_val > 0: ratio = prior_target_val / prior_recent_val; pred_ratio = last_obs * ratio. Else: pred_ratio = last_obs. f. Compute pred_prior: mean of all observations within ±14 days of target_cand. If no obs in ±14d, use ±28d. If still none, pred_prior = prior_target_val. g. prediction = 0.7 * pred_ratio + 0.3 * pred_prior. 4. If gap_days > 28 (long-lag): use parent's window-mean logic unchanged. 5. Clamp to [0, inf). Write to ./working/prediction.json. Fallback: empty df → 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "pred_ratio = 142*(459/231)≈282; pred_prior = mean of obs within ±14d of 2023-11-23 (window includes 2023-11-25=459 and 2023-11-11=231); final prediction = 0.7*282 + 0.3*pred_prior, which lies between min(282,pred_prior) and max(282,pred_prior)"
      }
    }
  ]
}