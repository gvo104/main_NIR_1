{
  "directions": [
    {
      "title": "Holt-Seasonal blend for short lags",
      "hypothesis": "For h <= 8, a locally fitted Holt level/trend plus the closest prior-year target week will beat the parent's smoothed 3-week ratio, which discards local trend except in fallback. The short_lag recent rise from 15 to 55 is a short-horizon trend signal, so MAE should fall mainly on the 28 fourteen-day origins.",
      "rationale": "Ancestor n006 Holt-Seasonal Blend has MAE 263.66, lower than n014 334.04 and parent n031 394.20, showing the smoothed ratio degraded the stronger trend-seasonal baseline.",
      "implementation_instructions": "Use ./input/history.csv and ./input/task.json. Sort by date; y admissions, target_end_date, last_obs_date. h = max(1, round((target_end_date - last_obs_date).days / 7.0)). For h <= 8: fit Holt DEX on all available y with alpha [0.1,0.3,0.5,0.7,0.9], beta [0.01,0.05,0.1,0.3,0.5], minimizing one-step-ahead MAE on the last 20% of y (at least 2 training and 1 validation rows; tie-break lower alpha then lower beta). This validation uses only weeks published before issue_date. Forecast h steps from the final level and trend. Find seasonal anchor closest to target_end_date - 364d; if farther than 21d, try target_end_date - 728d. If an anchor exists, prediction = 0.5 * holt_fc + 0.5 * anchor; otherwise holt_fc. If len(y) < 4, holt_fc = max(y[-1], 0). For h > 8, use the seasonal anchor alone; if no anchor, use median of last 12 weeks, else 0. Clip to finite nonnegative and write. Fallback: nearest valid anchor, last observation, 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2023-11-25",
          "2024-11-09"
        ],
        "expected": "h = 2; short-lag branch selected; Holt uses 2024-11-09 (55) and seasonal anchor is 2023-11-25 (178); prediction is the average of the Holt 2-week forecast and 178, not the smoothed ratio."
      }
    },
    {
      "title": "Capped long-lag interannual adjustment",
      "hypothesis": "For h > 8, the last released week is the only current-year signal. Scaling the prior-year target by a capped current/LY-last-week ratio and blending it with the raw anchor should improve the 7 long-lag origins when interannual severity differs, while the 0.5-2.0 cap and 50/50 blend prevent extreme overreaction.",
      "rationale": "long_lag shows last observation 2024-04-27 = 163 and same-week last year 2023-04-29 = 37, but the parent long-lag uses only 2023-11-18 = 123 and discards the current-year relative level.",
      "implementation_instructions": "Use ./input/history.csv and ./input/task.json. Sort by date; y admissions, target_end_date, last_obs_date. h = max(1, round((target_end_date - last_obs_date).days / 7.0)). For h <= 8: fit Holt DEX on all available y with alpha [0.1,0.3,0.5,0.7,0.9], beta [0.01,0.05,0.1,0.3,0.5], minimizing one-step-ahead MAE on last 20%; forecast h. Anchor = closest to target_end_date - 364d, else -728d within 21d. If anchor exists, prediction = 0.5 * holt_fc + 0.5 * anchor; else holt_fc; if len(y) < 4, holt_fc = max(y[-1], 0). For h > 8: raw_anchor = closest observation to target_end_date - 364d, else target_end_date - 728d, else median(last 12 weeks). current = y[-1]; ly_current = closest observation to last_obs_date - 364d. If ly_current exists within 21 days and ly_current >= 5, ratio = current / ly_current, capped_ratio = min(max(ratio, 0.5), 2.0), adjusted = raw_anchor * capped_ratio, prediction = 0.5 * raw_anchor + 0.5 * adjusted. If the denominator is zero or too small, or ly_current is missing, use raw_anchor; if raw_anchor is missing, use max(y[-1], 0). Clip finite nonnegative and write.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-04-29",
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "h = 29; long-lag branch; raw anchor 2023-11-18 = 123, ratio 163 / 37 capped to 2.0, adjusted 246; prediction = 0.5 * 123 + 0.5 * 246 = 184.5."
      }
    }
  ]
}