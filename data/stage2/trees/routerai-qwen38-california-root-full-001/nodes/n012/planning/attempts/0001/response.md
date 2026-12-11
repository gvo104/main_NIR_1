{
  "directions": [
    {
      "title": "Revert short-lag to persistence",
      "hypothesis": "The 4-week EWA (half-life ~2 weeks) biases the forecast toward older weeks at different seasonal levels. Persistence (last observation only) scored 525.77 (n000) versus 642.47 (n012) overall, indicating the EWA adds error on the 28 short-lag origins where the last observation is only 14 days stale and already reflects the current trajectory.",
      "rationale": "Ancestor n000 (pure persistence, MAE 525.77) outperformed n012 (4-week EWA, MAE 642.47) by 117 points. The 28 short-lag origins dominate the score, and the EWA's 25% weight on the observation 3 weeks prior pulls the estimate away from the most current level during volatile seasonal transitions.",
      "implementation_instructions": "Read history.csv and task.json. Compute gap_days = (target_end_date - last_obs_date).days. If gap_days <= 28: prediction = last observation value (persistence). If gap_days > 28: compute cand = target_end_date - 364 days; find all observations within ±14 days of cand and take their mean; if none within ±14, widen to ±28; if still none, use overall median of all observations. Fallback for empty history: prediction = 0. Clamp to [0, inf). Write {\"prediction\": value} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "gap_days = 14 ≤ 28, so the short-lag branch is taken and prediction equals the last observation value 142 exactly."
      }
    },
    {
      "title": "Seasonal ratio scaling for short-lag",
      "hypothesis": "The ratio of the prior-year target-week value to the prior-year recent-week value captures the intra-seasonal trajectory (ramp-up or decay). Scaling the last observation by this ratio should improve MAE when the season is changing direction, which persistence misses entirely. Expected benefit on short-lag origins where the season is in a growth or decline phase.",
      "rationale": "In the short_lag fixed input, prior-year values at the target period (2023-11-25: 459) and recent period (2023-11-11: 231) show a ~2× increase over two weeks, indicating a steep seasonal ramp. Persistence at 142 ignores this trajectory; ratio scaling would project ~282, better matching the expected seasonal level at the target date.",
      "implementation_instructions": "Read history.csv and task.json. Compute gap_days. If gap_days <= 28: (1) Compute target_cand = target_end_date - 364 days; find the observation in history nearest to target_cand (by absolute date difference) → prior_target_val. (2) Compute recent_cand = last_obs_date - 364 days; find the observation nearest to recent_cand → prior_recent_val. (3) If prior_target_val and prior_recent_val both exist and prior_recent_val > 0: ratio = prior_target_val / prior_recent_val; prediction = last_obs * ratio. (4) Fallback: if either prior-year observation is missing or prior_recent_val == 0, use persistence (last_obs). If gap_days > 28: use ±14-day prior-year window mean around target_end_date - 364; fallback ±28; fallback overall median. Fallback for empty history: 0. Clamp to [0, inf). Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "target_cand = 2023-11-24, nearest obs is 2023-11-25 (459); recent_cand = 2023-11-09, nearest obs is 2023-11-11 (231); ratio = 459/231 ≈ 1.99; prediction = 142 × 1.99 ≈ 282, which is greater than the persistence value 142."
      }
    }
  ]
}