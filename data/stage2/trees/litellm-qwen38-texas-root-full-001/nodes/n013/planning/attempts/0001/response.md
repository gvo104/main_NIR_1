{
  "directions": [
    {
      "title": "Revert to simple persistence for short-lag, keep seasonal for long-lag",
      "hypothesis": "The 2-week trend extrapolation (adding half the 2-week change) adds noise without improving accuracy. The last observation alone is a more robust short-horizon predictor for weekly flu admissions. Expected MAE improvement from ~565 to ~530 by removing the harmful trend component.",
      "rationale": "n000 (pure last-observation persistence) scored MAE 514.29 and n005 (persistence for short-lag + seasonal for long-lag) scored 529.8, both substantially better than the parent's 564.67. The trend adjustment in the parent consistently degrades performance across the 28 short-lag origins.",
      "implementation_instructions": "Read task.json and history.csv. Filter to rows with date <= issue_date. If empty, predict 0.0. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: prediction = max(0, last_obs_admissions). If lag_days > 28: compute seasonal_target = target_end_date - 364 days; find the history row whose date is closest to seasonal_target; if within 7 days, prediction = max(0, that row's admissions); otherwise prediction = max(0, last_obs_admissions). Write {\"prediction\": value} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "lag_days = 14 <= 28, so short-lag branch; forecast equals last observation value 182.0"
      }
    },
    {
      "title": "Seasonal ratio method for short-lag origins",
      "hypothesis": "The ratio of the latest observation to its same-week-last-year counterpart captures the current flu season's relative intensity. Multiplying this ratio by last year's target-week value yields a forecast that adapts to both seasonal timing and interannual variation. Expected to outperform pure persistence when current-season intensity differs from last year (ratio deviates from 1).",
      "rationale": "The parent discards the seasonal pattern entirely for short-lag origins, using only recent values. The supplied calendar rows (2023-11-11: 427, 2023-11-25: 534) provide a seasonal anchor, while recent rows (2024-11-09: 182) provide the current intensity signal, enabling a ratio-based adjustment that the parent does not exploit.",
      "implementation_instructions": "Read task.json and history.csv, filter to date <= issue_date, sort by date. If empty, predict 0.0. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28 (short-lag): (1) Compute ref_date = last_obs_date - 364 days; find history row closest to ref_date; if within 7 days and its admissions > 0, set ratio = last_obs / that_admissions. (2) Compute seasonal_target = target_end_date - 364 days; find history row closest to seasonal_target; if within 7 days, prediction = max(0, ratio * that_admissions). Fallbacks: if either seasonal row not found within 7 days, or denominator <= 0, use prediction = max(0, last_obs_admissions). If lag_days > 28 (long-lag): compute seasonal_target = target_end_date - 364 days; find closest history row; if within 7 days, prediction = max(0, that row's admissions); else prediction = max(0, last_obs_admissions). Write result to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "ratio = 182/427 ≈ 0.426; seasonal target row 2023-11-25 has value 534; forecast ≈ 0.426 × 534 ≈ 227.6"
      }
    }
  ]
}