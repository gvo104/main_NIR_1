{
  "directions": [
    {
      "title": "Ratio-only short-lag seasonal forecast",
      "hypothesis": "At 14-day leads, last year's target-versus-same-lag weekly growth should adjust the current level rather than be averaged into last year's target level. This is expected to lower MAE on the 28 short-lag origins when the current-year level differs from last year, especially when the ratio and target analogue diverge.",
      "rationale": "Ancestor n014, whose short-lag mechanism was the seasonal ratio without the 50/50 target-analogue blend, had MAE 4946.14, lower than selected parent n030's 5931.57, indicating the fixed blend reduced overall performance.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Keep rows with date <= issue_date, sort by date, and use target_end_date for alignment. If empty, output 0.0; if one row, output that value. Compute last_obs_date and last_obs from the final row and gap_days = target_end_date - last_obs_date. For gap_days > 28, retain the parent's direct annual-analogue branch. For gap_days <= 28, find obs_a nearest target_end_date - 364 days and obs_b nearest last_obs_date - 364 days by absolute date difference, choosing the earlier date on ties; each is valid if within 28 days. If both are valid and obs_b > 0, prediction = last_obs * obs_a / obs_b. Otherwise prediction = last_obs. Do not blend with obs_a. Required inputs are only task.json and history.csv. Fallbacks: missing analogue or zero denominator uses last_obs in the short-lag branch; ensure the final value is finite and clipped to >= 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "gap_days=14 uses the short branch; valid 2023-11-25=4387 and 2023-11-11=2776, so prediction=2516*4387/2776, about 3976.1, not the parent 50/50 blend."
      }
    },
    {
      "title": "Long-lag ratio-adjusted annual analogue",
      "hypothesis": "For 161-203-day leads, the last observed week can encode the current season's scale, while last year's same-lag-to-target ratio can encode seasonal growth. Scaling the last-year target by the current observation relative to last-year same-lag should improve the seven long-lag origins when current and prior-year same-lag levels differ.",
      "rationale": "The fixed long_lag case has a 203-day gap with last observation 2024-04-27=2337, valid target analogue 2023-11-18=3422, and valid same-lag analogue 2023-04-29=909, so a finite ratio-adjusted forecast is available and differs from the parent's direct 3422.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Keep rows with date <= issue_date, sort by date. If empty, output 0.0; if one row, use that value as a finite fallback. Keep the parent's short-lag branch unchanged for gap_days <= 28. For gap_days > 28, compute last_obs_date and last_obs from the final row, target_analogue_date = target_end_date - 364 days, and same_lag_analogue_date = last_obs_date - 364 days. Find the nearest row to each analogue date, choosing the earlier date on ties, and mark valid if within 28 days. If the target analogue is valid, the same-lag analogue is valid, and same_lag_admissions > 0, prediction = last_obs * target_admissions / same_lag_admissions. Otherwise, if the target analogue is valid, prediction = target_admissions; otherwise prediction = 0.0. Required inputs are only task.json and history.csv. Fallbacks: zero or invalid same-lag denominator uses the direct target analogue when available; missing target analogue outputs 0.0; final value must be finite and nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap_days=203 uses the long branch; valid 2023-11-18=3422 and 2023-04-29=909, so prediction=2337*3422/909, about 8797.8, not the parent direct 3422."
      }
    }
  ]
}