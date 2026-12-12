{
  "directions": [
    {
      "title": "Seasonal blend for short-lag origins",
      "hypothesis": "When the influenza season is in a rapid ramp-up phase (recent values trending sharply upward), pure persistence underestimates the target week. Blending the last observation with the prior-year same-week value at 50/50 weight captures the seasonal acceleration, reducing under-prediction on short-lag origins where the target falls in the rising phase of the season.",
      "rationale": "In the short_lag fixed input, recent admissions rise from 30 to 142 over six weeks while the prior-year same week (2023-11-25) recorded 459 admissions. The parent's persistence predicts 142, which is likely far below the true value given the steep seasonal ramp. The prior-year signal discards no information the parent already has and directly addresses the ramp-up bias.",
      "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28: compute cand = target_end_date - 364 days. Find the observation nearest to cand (by absolute date difference). Let prior_year_val = that observation's admissions. prediction = 0.5 * last_obs_admissions + 0.5 * prior_year_val. Fallback: if no observation exists within 60 days of cand, use persistence alone (last_obs_admissions). 4. If gap_days > 28: keep the parent's seasonal branch unchanged (max of ±21 days around cand, with existing fallbacks). 5. Clamp to [0, inf), ensure finite, write to ./working/prediction.json. Required inputs: history.csv, task.json. No new dependencies needed.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Prediction equals 0.5*142 + 0.5*459 = 300.5, which is strictly greater than the parent's persistence value of 142, confirming the seasonal blend branch activates and lifts the forecast."
      }
    },
    {
      "title": "Mean-based prior-year window for long-lag origins",
      "hypothesis": "Taking the maximum of a prior-year window selects the single highest week, which overestimates the target week's value when the target does not coincide exactly with the prior-year peak. The arithmetic mean of observations within ±14 days of the prior-year date provides a more stable central-tendency estimate, as evidenced by n005's lower MAE (516.0 vs 559.4).",
      "rationale": "Ancestor n005 used the mean of a ±14-day window and achieved MAE 516.0, while the parent's max of ±21 days achieved 559.4. The 43.4-point degradation is direct evidence that the max operator introduces upward bias on long-lag origins where the target week is near but not exactly at the prior-year peak.",
      "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28: keep the parent's persistence branch unchanged. 4. If gap_days > 28: compute cand = target_end_date - 364 days. Find all observations within ±14 days of cand. If any exist: prediction = arithmetic mean of their admissions values. Fallback 1: widen to ±28 days, take mean. Fallback 2: overall median of all admissions. Fallback 3: 0. 5. Clamp to [0, inf), ensure finite, write to ./working/prediction.json. Required inputs: history.csv, task.json. No new dependencies needed.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "Prediction equals the arithmetic mean of all observations within ±14 days of 2023-11-18 (which includes the known value 360 on 2023-11-18), and is strictly less than or equal to the parent's max-based prediction for the same window."
      }
    }
  ]
}