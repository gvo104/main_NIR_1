{
  "directions": [
    {
      "title": "Damped trend extrapolation for short-lag",
      "hypothesis": "During epidemic ramp-up, pure persistence under-predicts the next week; during decline, it over-predicts. A damped linear trend over the last 3 observations (damping=0.5) exploits the recent slope signal that the parent discards, reducing MAE on the 28 short-lag origins while the damping prevents overshoot at peaks.",
      "rationale": "The short_lag recent rows show a clear upward trajectory (30, 30, 70, 130, 89, 142) where the last 3 values (70, 130, 142) have a positive slope of ~36/week. Pure persistence predicts 142, but the epidemic is still accelerating. Conversely, n010's weighted average (609.65 MAE) showed that smoothing toward the mean hurts, confirming that the directional signal matters and should be used via extrapolation rather than averaging.",
      "implementation_instructions": "Read task.json and history.csv as in parent. Compute gap_days = (target_end_date - last_obs_date).days. If gap_days <= 28: take the last min(3, n) observations. If n >= 3: compute slope = (val[-1] - val[-3]) / 2.0 (average weekly change over 2-week span). prediction = val[-1] + 0.5 * slope. If n == 2: prediction = val[-1] + 0.5 * (val[-1] - val[-2]). If n == 1: prediction = val[-1]. Clamp prediction to [0, val[-1] * 2.5] to prevent extreme extrapolation. If gap_days > 28: use parent's prior-year median logic unchanged (cand = target_end_date - 364d; median of observations within 14d, expand to 28d, fallback to overall median). Fallback: if history empty, prediction = 0. Ensure finite and nonnegative before writing.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-09"],
        "expected": "Trend branch active: last 3 values are 70, 130, 142; slope = (142-70)/2 = 36; prediction = 142 + 0.5*36 = 160.0, which exceeds the parent's pure persistence value of 142."
      }
    },
    {
      "title": "Seasonal ratio scaling for long-lag",
      "hypothesis": "Flu season intensity is correlated within a year: if the current spring level is substantially higher (or lower) than the prior year's spring, the upcoming November peak will likely differ from last year's November. Scaling the prior-year target by a bounded ratio of current-to-prior seasonal medians captures this information the parent discards, improving the 7 long-lag origins.",
      "rationale": "In the long_lag case, the last observation (2024-04-27) is 151 while the calendar row for 2023-04-29 is only 26, indicating the 2024 season is running ~6x higher than 2023 in spring. The parent would forecast ~360 (prior-year Nov value) without adjusting for this intensity shift. A bounded ratio (clamped to [0.5, 2.0]) would scale 360 upward, likely closer to the true 2024 November peak.",
      "implementation_instructions": "Read task.json and history.csv. Compute gap_days. If gap_days <= 28: use parent's pure persistence (last observation). If gap_days > 28: (1) Compute prior-year target: cand = target_end_date - 364d; collect observations within 14d of cand; if none, expand to 28d; if still none, use overall median. Call this py_target. (2) Compute current seasonal level: take the last min(6, n) observations, compute their median as cur_level. (3) Compute prior seasonal level: find observations in history within 28 days of (last_obs_date - 364d); if found, compute their median as prior_level. If prior_level > 0: ratio = cur_level / prior_level; clamp ratio to [0.5, 2.0]; prediction = py_target * ratio. If prior_level == 0 or no prior-season observations found: prediction = py_target (fallback to parent). Ensure prediction is finite and nonnegative. Write to prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"],
        "expected": "Ratio branch active: cur_level = median of last 6 (175,181,150,178,154,151) = 164.5; prior_level from obs near 2023-04-29 includes 26; ratio = 164.5/26 clamped to 2.0; py_target = 360; prediction = 360*2.0 = 720.0, exceeding parent's ~360."
      }
    }
  ]
}