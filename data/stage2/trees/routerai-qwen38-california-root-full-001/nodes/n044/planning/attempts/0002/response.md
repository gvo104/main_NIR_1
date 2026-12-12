{
  "directions": [
    {
      "title": "Multiplicative seasonal ratio for short-lag",
      "hypothesis": "Replacing the additive prior-year 14-day delta with a proportional (ratio-based) seasonal adjustment better captures seasonal acceleration when the current season's baseline differs from the prior year. Expected effect: more accurate forecasts on the 28 short-lag origins where level differences between seasons make absolute deltas less transferable.",
      "rationale": "The parent adds 0.25*(prior_target - prior_base) = 57 to last=142, giving 199. But the prior-year base (231) is 63% higher than the current last (142), so the absolute delta of 228 (scaled to 57) may overstate the proportional acceleration. A ratio-based approach scales the seasonal change by the current level, yielding a prediction that adapts to the season's actual intensity.",
      "implementation_instructions": "For lag_days <= 28 (short-lag): 1) Set last to the last finite nonnegative admission (fallback: median of last 3, else 0). 2) Compute prior_target_date = target_end_date - 364 days, prior_base_date = target_end_date - 378 days. 3) Find closest observation to each date within 7 days (same find_closest_obs logic). 4) If either is missing or prior_base_val <= 0, prediction = last. 5) Otherwise compute ratio = prior_target_val / prior_base_val, seasonal_factor = 1.0 + 0.25 * (ratio - 1.0), clip seasonal_factor to [0.75, 1.50]. 6) prediction = last * seasonal_factor, clamped to finite nonnegative. For lag_days > 28: keep the parent's long-lag branch unchanged. Required inputs: history.csv, task.json. Fallback: zero denominators (prior_base_val <= 0) trigger prediction = last.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "prediction = 142 * (1 + 0.25*(459/231 - 1)) ≈ 142 * 1.247 ≈ 177, within range [150, 200]"
      }
    },
    {
      "title": "Recency-weighted base with prior-year delta",
      "hypothesis": "Replacing the single last observation with an exponentially weighted average of the last 4 observations reduces sensitivity to single-week noise while preserving recency emphasis. Expected effect: lower MAE on short-lag origins where the final observation is an outlier relative to the recent trajectory, without sacrificing responsiveness to genuine level shifts.",
      "rationale": "The parent uses last=142 as the base, but the preceding week was 89 (a 60% drop) and the one before was 130. The last observation may reflect a transient spike. A recency-weighted average (weights 0.1, 0.2, 0.3, 0.4 for obs[-4] through obs[-1]) gives base ≈ 116.5, which is more representative of the recent level. Adding the same seasonal delta (57) yields ≈ 173.5, a more conservative and potentially more accurate forecast.",
      "implementation_instructions": "For lag_days <= 28 (short-lag): 1) Take the last min(4, n) observations. If n >= 4, apply weights [0.1, 0.2, 0.3, 0.4] (oldest to newest) to compute base. If n < 4, use equal weights on available observations. If all values are non-finite or negative, base = 0. 2) Compute prior_target_date = target_end_date - 364 days, prior_base_date = target_end_date - 378 days. 3) Find closest observation to each date within 7 days. 4) If either is missing, nonfinite, or <= 0, prediction = base. 5) Otherwise seasonal_add = 0.25 * (prior_target_val - prior_base_val), clipped to [-100, 100]. 6) prediction = base + seasonal_add, clamped to finite nonnegative. For lag_days > 28: keep the parent's long-lag branch unchanged. Required inputs: history.csv, task.json. Fallback: if n == 0, prediction = 0.0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-11-02", "2024-11-09"],
        "expected": "base = 0.1*70 + 0.2*130 + 0.3*89 + 0.4*142 = 116.5; prediction = 116.5 + 57 = 173.5, within range [150, 195]"
      }
    }
  ]
}