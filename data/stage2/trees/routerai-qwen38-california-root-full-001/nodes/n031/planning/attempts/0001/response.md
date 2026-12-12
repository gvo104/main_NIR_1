{
  "directions": [
    {
      "title": "Revert long-lag to seasonal naive (single nearest prior-year)",
      "hypothesis": "The multi-year median for long-lag aggregates a small number of prior-year same-week values (often only 1-2) and is sensitive to atypical peaks or troughs in any single year. A single nearest prior-year value (seasonal naive) avoids this aggregation bias. Expected effect: reduces long-lag MAE by removing the median's sensitivity to outlier years, recovering the n014-level performance (516 vs 544). Applies to the 7 long-lag origins (161-203 day gap).",
      "rationale": "The parent (n031, MAE 544.03) regressed from n014 (MAE 516.03) solely due to the long-lag mechanism change from seasonal naive to multi-year median. Since both use identical persistence for the 28 short-lag origins, the 28-point MAE increase is entirely attributable to the 7 long-lag origins, indicating the median is worse in this regime.",
      "implementation_instructions": "Replace the long-lag branch (>28 day gap) as follows: (1) Compute prior_year_target = target_end_date - 364 days. (2) Find the nearest observation in history within 7 days of prior_year_target (earlier date wins ties). (3) If found, prediction = that observation's admissions value. (4) Fallback if not found: use the median of all admissions in history. (5) Fallback if history is empty: prediction = 0. Keep the short-lag branch (<=28 days) unchanged as persistence (last observed value). Clip to nonnegative finite.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"],
        "expected": "The long-lag branch activates (gap 203 days > 28). prior_year_target = 2024-11-16 - 364d = 2023-11-18. Nearest observation within 7 days is 2023-11-18 with value 360. Prediction equals 360."
      }
    },
    {
      "title": "Two-week average for short-lag persistence",
      "hypothesis": "Weekly flu admissions have high week-to-week variance. The last single observation may be an upward or downward spike relative to the underlying level. Averaging the last two observations reduces the variance of the forecast estimator. Expected effect: modest MAE reduction on the 28 short-lag origins by smoothing single-week noise, while still tracking recent level closely (2-week window is short enough to follow trends).",
      "rationale": "In the short_lag case, the last two values are 89 and 142 (a 53-unit swing in one week). Pure persistence outputs 142, which may overstate the level if 142 is a spike. The 2-week average (115.5) is a more stable estimate of the current level. The parent discards the second-most-recent observation entirely, which carries information about the current level.",
      "implementation_instructions": "Modify the short-lag branch (<=28 day gap): (1) If history has at least 2 rows, prediction = mean of the last two admissions values. (2) Fallback if only 1 row: prediction = that single value (reduces to persistence). (3) Fallback if 0 rows: prediction = 0. Keep the long-lag branch unchanged from the parent (multi-year seasonal median). Clip to nonnegative finite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "The short-lag branch activates (gap 14 days <= 28). Last two observations are 2024-11-09 (142) and 2024-11-02 (89). Prediction = (142 + 89) / 2 = 115.5."
      }
    }
  ]
}