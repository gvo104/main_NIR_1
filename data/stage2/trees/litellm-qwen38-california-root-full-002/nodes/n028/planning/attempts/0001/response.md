{
  "directions": [
    {
      "title": "Trend-extrapolated persistence blend",
      "hypothesis": "At 14-day lead times (28 of 35 origins), admissions are often in a rising or falling phase of the flu season. A 1-week linear trend extrapolation added to the persistence signal captures momentum that the single latest observation misses, reducing MAE especially in early-season (rising) and late-season (falling) periods.",
      "rationale": "In the short_lag case, the last 6 values are 30, 30, 70, 130, 89, 142 showing a clear upward trend. The parent uses only the latest value (142) as P, ignoring that the trajectory suggests the next week will likely exceed 142. The persistence baseline (n000, MAE 525.77) already outperforms the pure seasonal anchor (n001, MAE 896.86), confirming current-level signals dominate at short lead times; enhancing that signal with trend should further reduce error.",
      "implementation_instructions": "For short-lag origins (gap <= 60 days): (1) Compute P as before (latest admission). (2) Fit OLS linear regression to the last min(6, n) weeks of admissions vs. week index (0..k-1). (3) Extrapolate 1 week: P_trend = intercept + slope*(k). (4) Clip P_trend to [0, 2*P] to prevent extreme extrapolation. (5) If fewer than 4 data points available, set P_trend = P. (6) Compute S identically to parent (52-week analogue with fallbacks). (7) Forecast = 0.7*P_trend + 0.3*S. (8) If S nonfinite, use P_trend; if P_trend nonfinite, use S. For long-lag origins (gap > 60 days): retain the parent's multi-year same-week median with scale factor unchanged. Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback: if history has fewer than 4 rows, use overall median as forecast.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Trend slope over last 6 weeks is positive (30→142), so P_trend > 142 and forecast > parent's 0.7*142+0.3*459 = 237.1. Expected forecast approximately 250-260."
      }
    },
    {
      "title": "Multiplicative level-times-seasonal-index model",
      "hypothesis": "The parent's additive blend (0.7*P + 0.3*S) is suboptimal when seasonal variation is large relative to the current level. A multiplicative model (current_level × seasonal_ratio) better captures the interaction between level and season, particularly when the current season's intensity differs from last year's, reducing MAE on origins where the season is milder or stronger than the analogue.",
      "rationale": "In the short_lag case, P=142 but S=459 (2023-11-25), a 3.2x difference. The additive blend gives 237, which is an arithmetic mean that may not reflect the true multiplicative relationship. The recent 4-week median is 109.5, and the 52-week analogue is 459, implying a seasonal multiplier of ~4.2x over the base level. A multiplicative model (109.5 × seasonal_ratio) would produce a different, potentially more accurate estimate than the additive blend.",
      "implementation_instructions": "For short-lag origins (gap <= 60 days): (1) Level = median of the last 4 admissions (use last 3 if only 3 available; use last 1 if only 1). (2) S = 52-week seasonal anchor (same logic as parent: nearest row to target_end_date - 364 days within 14 days, with fallbacks). (3) Find corresponding last-year rows: for each of the last 4 current dates, look for a row within 7 days of (date - 364 days). Collect all found values. (4) If at least 1 corresponding last-year row found with value > 0: seasonal_ratio = S / median(corresponding_last_year_values). Forecast = Level * seasonal_ratio, clipped to [0, 5*Level]. (5) If no corresponding last-year rows found or all zero: fall back to parent's additive blend 0.7*P + 0.3*S. (6) If S nonfinite, use Level. For long-lag origins: retain parent's branch unchanged. Required inputs: history.csv, task.json. Fallback: if history has fewer than 2 rows, use the single available value or 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09", "2023-11-11"],
        "expected": "Multiplicative branch taken (2023-11-11:231 is a valid corresponding last-year row). Level = median(70,130,89,142) = 109.5. S = 459. seasonal_ratio = 459/231 ≈ 1.99. Forecast ≈ 109.5 × 1.99 ≈ 218, distinct from parent's additive 237."
      }
    }
  ]
}