{
  "directions": [
    {
      "title": "Extend seasonal ratio to long-lag origins",
      "hypothesis": "The seasonal ratio mechanism (last_obs × v2/v1 where v1, v2 are last-year values at current and target dates) captures the seasonal trajectory change. The parent restricts it to lag ≤ 28 days and falls back to a single-point seasonal naive for long-lag origins. Extending the ratio to long-lag origins should reduce MAE on the 7 long-lag origins (20% of total) by accounting for the spring-to-November amplification pattern rather than anchoring to a single last-year point that ignores this year's level shift.",
      "rationale": "The parent improved MAE from 6235.6 (n014, persistence for short-lag) to 4946.1 (n030, seasonal ratio for short-lag) — a 1290-point gain entirely from the short-lag method change. The same ratio mechanism is logically applicable to long-lag: for the long_lag case (target 2024-11-16, last obs 2024-04-27 at 2337), v1 = 2023-04-29 (909) and v2 = 2023-11-18 (3422) give ratio ≈ 3.76, yielding prediction ≈ 8787 vs. the parent's seasonal-naive 3422. The ratio incorporates this year's elevated spring level (2337 vs. 909 last year), which the single-point seasonal naive discards.",
      "implementation_instructions": "Modify the lag threshold: remove the 28-day cutoff. For ALL origins (both short and long lag), apply the seasonal ratio: (1) compute seasonal_last_date = last_obs_date − 364 days; (2) compute seasonal_target_date = target_end_date − 364 days; (3) v1 = closest observation to seasonal_last_date within 21 days; (4) v2 = closest observation to seasonal_target_date within 21 days; (5) if v1 is not None, v1 > 0, and v2 is not None: ratio = v2/v1 clipped to [0.2, 5.0], prediction = last_obs_value × ratio; (6) fallback if v1 is None or v1 == 0 or v2 is None: use the existing seasonal-naive logic (closest obs to target_end_date − 364 days within 14 days, then 28 days, then monthly mean, then overall mean). No new inputs required. Deterministic. Runtime unchanged.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Enters the seasonal-ratio branch (not seasonal-naive fallback): v1=909 at 2023-04-29, v2=3422 at 2023-11-18, ratio≈3.76 within [0.2,5], prediction = 2337 × 3.76 ≈ 8787 (≠ 3422 which the parent's seasonal naive would produce)"
      }
    },
    {
      "title": "Two-week smoothed seasonal ratio for short-lag",
      "hypothesis": "A single-observation ratio (v2/v1) is sensitive to weekly noise in either v1 or v2. Averaging the last two observations and the two corresponding last-year observations produces a smoother ratio that better estimates the true seasonal trajectory, reducing variance on the 28 short-lag origins (80% of MAE) without biasing the mean.",
      "rationale": "The parent uses only the single last observation (last_obs_value) and a single ratio of two last-year points. For the short_lag case, the last two observations are 2024-11-09 (2516) and 2024-11-02 (1440), averaging to 1978, versus the single last value of 2516. The corresponding last-year dates (2023-11-11 and 2023-11-04) would provide two v1 values to average, and the two last-year target dates (2023-11-25 and 2023-11-18) would provide two v2 values. The calendar_rows confirm 2023-11-25=4387 and 2023-11-11=2776 are available. Smoothing the ratio over two weeks reduces the impact of a single anomalous week on either side.",
      "implementation_instructions": "For origins with lag_days ≤ 28: (1) Take the last 2 observations: obs_recent = [value at last_obs_date, value at last_obs_date − 7 days]. If only 1 observation exists, fall back to the parent's single-point ratio. (2) For each of the 2 recent observation dates d_i, find v1_i = closest obs to (d_i − 364 days) within 21 days. (3) For each of the 2 recent observation dates d_i, find v2_i = closest obs to (d_i + lag_days − 364 days) within 21 days, where lag_days = (target_end_date − last_obs_date).days. (4) Compute mean_v1 = mean of available v1_i values (where v1_i is not None and > 0); mean_v2 = mean of available v2_i values. (5) If mean_v1 > 0 and mean_v2 is not None: ratio = mean_v2 / mean_v1 clipped to [0.2, 5.0]; prediction = mean(obs_recent) × ratio. (6) Fallback: if fewer than 2 valid v1 or v2 values, use the parent's single-point ratio. If that also fails, use persistence. For lag_days > 28: retain the parent's seasonal-naive logic unchanged. Deterministic, no new inputs.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"],
        "expected": "Uses 2-point smoothed ratio: mean_recent = (2516+1440)/2 = 1978; v1 values from 2023-11-11 (2776) and 2023-11-04 (looked up in history); v2 values from 2023-11-25 (4387) and 2023-11-18 (looked up); prediction = 1978 × smoothed_ratio, which differs from the parent's 2516 × single_ratio"
      }
    }
  ]
}