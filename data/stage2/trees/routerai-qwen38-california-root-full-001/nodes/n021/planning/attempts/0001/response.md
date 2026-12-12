{
  "directions": [
    {
      "title": "Short-lag prior-year 14-day seasonal delta",
      "hypothesis": "Twenty-eight of 35 validation origins are 14-day short-lag, so the short-lag branch dominates MAE. The parent's last-4 mean discards phase-specific seasonal acceleration. Adding a shrunken prior-year 14-day change from target-378 to target-364 to the latest observation should improve forecasts when the season is rising or falling at the same calendar phase.",
      "rationale": "short_lag calendar rows show 2023-11-11=231 and 2023-11-25=459, a +228 prior-year 14-day increase, while recent 2024-11-09=142; the parent's last-4 mean would be 107.75, which is stale for a rising phase.",
      "implementation_instructions": "Modify only the parent's lag_days <= 28 branch. Read task.json and history.csv, sort by date, and compute lag_days = target_end_date - last_obs_date using calendar dates. If n == 0, output 0. Otherwise set last to the last finite nonnegative admission; if unavailable, use the median of the last up to 3 finite nonnegative values, else 0. Compute prior_target_date = target_end_date - timedelta(days=364) and prior_base_date = target_end_date - timedelta(days=378). In history, find the closest observation to each date within 7 days. If either match is missing, nonfinite, or <= 0, prediction = last. Otherwise seasonal_add = 0.25 * (prior_target_value - prior_base_value), clip seasonal_add to [-100, 100], and prediction = last + seasonal_add. Clamp prediction to a finite nonnegative number. Leave the parent long-lag branch unchanged. The method is deterministic and uses no randomization.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "Branch lag_days <= 28 is taken; prior_target 2023-11-25=459, prior_base 2023-11-11=231, last 2024-11-09=142, so seasonal_add=57 and prediction is 199.0."
      }
    },
    {
      "title": "Long-lag low-base guard for prior-year anchor",
      "hypothesis": "The seven gap origins with 160-203 day lead times need a stable seasonal anchor. The parent's ratio scaling can be unstable when the prior-year contemporaneous base is near zero. Suppressing the scale when that prior-year reference is below 30 preserves the prior-year target and should reduce inflated long-lag errors.",
      "rationale": "long_lag rows show 2024-04-27=151 next to prior-year 2023-04-29=26, while the prior-year target 2023-11-18=360; a ratio based on 26 is a low, noisy denominator.",
      "implementation_instructions": "Modify only the parent's lag_days > 28 branch. Read task.json and history.csv, sort by date, and compute lag_days = target_end_date - last_obs_date. If n == 0, output 0. Compute prior_target_date = target_end_date - timedelta(days=364) and take the closest history observation within 21 days as py_target_value. If py_target_value is missing, nonfinite, or <= 0, fallback to the overall finite positive median, else the last finite nonnegative value, else 0. Otherwise compute current_ref as the median of the last up to 4 observations. Compute prior_ref_date = last_obs_date - timedelta(days=364) and take the closest history observation within 7 days as prior_ref_value. If prior_ref_value is missing, nonfinite, <= 0, or < 30, or if current_ref is nonfinite or <= 0, prediction = py_target_value. Otherwise raw = current_ref / prior_ref_value, adj = 1 + 0.25 * (raw - 1), clip adj to [0.75, 1.25], and prediction = py_target_value * adj. Clamp prediction to a finite nonnegative number. Leave the parent short-lag branch unchanged. Scaling is performed only when prior_ref_value >= 30, so zero denominators are avoided.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "Branch lag_days > 28 is taken; py_target 2023-11-18=360 and prior_ref 2023-04-29=26 is below 30, so the low-base guard suppresses scaling and prediction is 360.0."
      }
    }
  ]
}