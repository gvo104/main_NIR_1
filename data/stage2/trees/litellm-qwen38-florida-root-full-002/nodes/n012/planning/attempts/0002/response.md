{
  "directions": [
    {
      "title": "Median YoY ratio scaling",
      "hypothesis": "Using the median of available YoY ratios instead of the recency-weighted mean reduces sensitivity to a single outlier ratio. When the most recent observation spikes or dips relative to its seasonal position, the weighted mean is pulled toward it, while the median remains stable. Expected to reduce MAE on origins where one of the last 3 observations is an anomaly.",
      "rationale": "n012 (weighted mean of 3 ratios, MAE 431.66) underperformed n005 (single most-recent ratio, MAE 369.16), indicating that the additional ratios with a weighted mean introduce net noise. A median aggregator is more robust than a weighted mean to a single extreme ratio while still using multiple observations.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lookup_date = target_end_date - 364 days. Find A at lookup_date (exact, then ±14-day nearest, then median fallback). Get last 3 observations; for each, compute its LY date (obs_date - 364) and find E in history (±14-day window). For each pair where E > 0, compute ratio = v/E. Apply seasonal-proximity guard: if d1_ly is >42 days from lookup_date, forecast = A. Otherwise, if ≥2 ratios available, scale = median(ratios); if 1 ratio, scale = that ratio; if 0, forecast = A. Clamp scale to [0.2, 5.0]. forecast = max(0, A * scale). Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Guard passes (d1_ly=2023-11-09, lookup=2023-11-25, distance=16 days < 42); forecast = 701 × median(available ratios) where ratio1 = 347/462 ≈ 0.751, clamped nonnegative"
      }
    },
    {
      "title": "Lag-adaptive persistence-analogue blend",
      "hypothesis": "For short-lag origins (14 days, 28 of 35), the most recent observation carries strong level information that the pure seasonal analogue discards. Blending persistence with the scaled analogue, weighted by lag distance (w = min(1, lag/56)), should improve MAE on the dominant short-lag subset while preserving the analogue for long-lag origins where persistence is stale.",
      "rationale": "The persistence baseline (n000, MAE 407.74) outperforms the parent (n012, MAE 431.66), showing the parent's multi-ratio scaling introduces net error for short-lag origins. A lag-adaptive blend retains the seasonal context (which gave n005 its MAE of 369.16) while recovering the level signal that pure persistence captures.",
      "implementation_instructions": "Read task.json and history.csv. Compute lag_days = (target_end_date - last_obs_date).days. Compute persistence P = last observation value. Compute scaled analogue S: lookup_date = target_end_date - 364; find A (exact, ±14-day, median fallback); find E at (last_obs_date - 364) with ±14-day window; if E > 0 and |d1_ly - lookup_date| ≤ 42, S = A * clamp(last_obs/E, 0.2, 5.0); else S = A. Compute w = min(1.0, lag_days / 56.0). forecast = (1 - w) * P + w * S. Clamp to max(0, forecast). Write to ./working/prediction.json. Fallback: if no observations, forecast = A.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "lag=203 days → w=1.0; guard fails (d1_ly=2023-04-27, lookup=2023-11-18, distance=205 days > 42) → S=A=652; forecast = 0×266 + 1×652 = 652"
      }
    }
  ]
}