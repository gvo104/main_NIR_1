{
  "directions": [
    {
      "title": "Exponentially weighted recent average for short-lag",
      "hypothesis": "A 4-week exponentially weighted average (half-life ≈ 2 weeks) of the most recent observations will reduce single-week noise while tracking the current level, lowering MAE on the 28 short-lag origins where the parent uses pure persistence. Expected effect: small but consistent improvement on short-lag origins where recent values are volatile (e.g., 89→142 swing).",
      "rationale": "The short_lag fixed input shows recent values 30, 30, 70, 130, 89, 142 — high week-to-week variability. Pure persistence (142) is a single noisy draw; a weighted average over the last 4 weeks (130, 89, 142 and one prior) smooths this while still reflecting the upward trend.",
      "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28: take the last 4 observations (or all if fewer). Assign exponential weights w_i = 0.5^(n-1-i) for i=0..n-1 (oldest to newest), normalize to sum to 1, compute weighted mean. Fallback: if only 1 observation, use it directly (reduces to persistence). 4. If gap_days > 28: use the parent's ±14-day prior-year window mean with the same fallbacks (±28, median, 0). 5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Prediction equals the exponentially weighted mean of the last 4 observations (130, 89, 142, and the 2024-10-19 value of 70) with weights 0.125, 0.25, 0.5, 0.625 normalized — specifically (70*0.125 + 130*0.25 + 89*0.5 + 142*1.0)/1.875 ≈ 113.4, which differs from the parent's persistence value of 142."
      }
    },
    {
      "title": "Prior-year peak-week selection for long-lag",
      "hypothesis": "Influenza seasons have a sharp 1-2 week peak. When the target week falls near the seasonal peak (Nov-Jan), the mean of a ±14-day window dilutes the peak with lower pre/post values, biasing the forecast downward. Selecting the maximum observation within ±21 days of target_end_date − 364 days better estimates the peak-week level. Expected effect: reduces under-prediction on long-lag origins whose target coincides with the seasonal peak.",
      "rationale": "The long_lag fixed input has target_end_date 2024-11-16 (prior-year date 2023-11-16). The calendar row 2023-11-18 shows 360 admissions while 2023-11-11 (from the short_lag calendar) shows 231 — a sharp rise. A ±14-day mean would blend these, but the peak-week value (360) is the better point estimate for a week at or near the peak.",
      "implementation_instructions": "1. Read history.csv and task.json. 2. Compute gap_days. 3. If gap_days <= 28: use the same exponentially weighted 4-week average as direction 1 (or persistence if fewer than 2 observations). 4. If gap_days > 28: compute cand = target_end_date − 364 days. Find all observations within ±21 days of cand. If any exist, prediction = max of their admissions values. Fallback 1: widen to ±35 days, take max. Fallback 2: overall median. Fallback 3: 0. 5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "The prior-year candidate date is 2023-11-16. The observation on 2023-11-18 (360 admissions) falls within ±21 days. The prediction should equal 360 (the max in the window), which is higher than the parent's window mean that would include lower surrounding weeks."
      }
    }
  ]
}