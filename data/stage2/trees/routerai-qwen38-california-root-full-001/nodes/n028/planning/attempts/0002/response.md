{
  "directions": [
    {
      "title": "Revert short-lag to pure persistence",
      "hypothesis": "The 50/50 blend with prior-year same-week value adds noise to short-lag forecasts. Ancestor n000 (persistence, MAE 525.77) and n005 (persistence for short-lag, MAE 516.05) both outperform the parent (MAE 549.7). Since 28 of 35 origins are short-lag, reverting to the last observation should reduce overall MAE by roughly 20-30 points.",
      "rationale": "n005 achieved the best MAE in the path (516.05) using persistence for the short-lag branch, while the parent's blend (n028) degraded to 549.7. The prior-year value for a short-lag target (e.g., 459 for 2023-11-25 when last obs is 142) is often from a different seasonal phase magnitude, inflating the blend.",
      "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute gap_days = (target_end_date - last_observation_date).days. 3. If gap_days <= 28: set prediction = float(df['admissions'].iloc[-1]) (pure persistence, no blending). 4. If gap_days > 28: keep the parent's long-lag logic unchanged (max of ±21 days window with fallbacks). 5. Clamp to [0, inf), ensure finite, write to ./working/prediction.json. Fallback: if history is empty, prediction = 0.0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "prediction equals 142.0 (the last observation on 2024-11-09), not the parent's blend of 0.5*142 + 0.5*459 = 300.5"
      }
    },
    {
      "title": "Mean prior-year window for long-lag",
      "hypothesis": "Taking the max of prior-year observations within a window selects the single highest week, which is an upper bound rather than a central estimate of the target. Using the mean provides a more stable estimate. Ancestor n005 (mean of ±14-day window, MAE 516.05) outperformed n013 (max of ±21-day window, MAE 559.4) on the 7 long-lag origins.",
      "rationale": "n005 used the mean of prior-year observations within ±14 days and achieved the best path MAE (516.05). The parent's max approach (inherited from n013, MAE 559.4) overestimates because influenza peaks are sharp and the max captures the peak week while the target may fall on the shoulder.",
      "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute gap_days = (target_end_date - last_observation_date).days. 3. If gap_days <= 28: prediction = float(df['admissions'].iloc[-1]) (persistence). 4. If gap_days > 28: compute cand = target_end_date - 364 days. Find all observations with |date - cand| <= 21 days. If any exist: prediction = mean of their admissions. Fallback 1: widen to ±35 days, take mean. Fallback 2: overall median of all admissions. Fallback 3: 0.0. 5. Clamp to [0, inf), ensure finite, write to ./working/prediction.json. Fallback for empty history: prediction = 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"],
        "expected": "prediction equals the mean of admissions for all observations within ±21 days of 2023-11-18; this value is strictly less than or equal to 360 (the max in that window) and greater than 0"
      }
    }
  ]
}