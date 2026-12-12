{
  "directions": [
    {
      "title": "Regime-aware: persistence for short-lag, prior-year for long-lag",
      "hypothesis": "The parent applies the prior-year analogue to all 35 origins, but 28 have only a 14-day gap where the last observation is the strongest signal. Switching to persistence (last observation) when gap ≤ 28 days should recover the baseline's advantage on those origins while retaining the seasonal benefit on the 7 long-lag origins. Expected MAE improvement primarily from the 28 short-lag origins.",
      "rationale": "The persistence baseline (n000) achieved MAE 525.77 while the parent (n001) achieved 896.86. Since 28 of 35 origins have a 14-day lag, the parent's prior-year value is systematically worse than the last observation on the majority of origins, dragging up the overall MAE.",
      "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv (parse dates, sort ascending). 2. Compute gap_days = (target_end_date - last_observation_date).days. 3. If gap_days <= 28: prediction = float(last_observation_admissions). 4. If gap_days > 28: compute cand = target_end_date - 364 days; find observation nearest to cand within 7 days (ties broken toward later date); prediction = that observation's admissions. 5. Fallback chain for step 4: if no obs within 7 days, use median of obs within 28 days of cand; if none, use overall median; if history empty, prediction = 0. 6. Clamp: if prediction is not finite or < 0, set to 0. 7. Write {\"prediction\": prediction} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Gap from last obs (2024-11-09) to target (2024-11-23) is 14 days ≤ 28, so the branch selects persistence: prediction equals 142.0 (the admissions value on 2024-11-09)."
      }
    },
    {
      "title": "Multi-week prior-year window for long-lag seasonal estimate",
      "hypothesis": "For the 7 long-lag origins, the parent uses a single prior-year week which is a noisy point estimate of the seasonal level. Averaging all prior-year observations within ±14 days of the target-minus-364 date reduces variance and gives a more stable seasonal anchor. Expected effect: lower MAE on the 7 long-lag origins by smoothing out single-week anomalies in the prior-year data.",
      "rationale": "The parent's prior-year logic picks exactly one observation (nearest to target−364 within 7 days). A single week's influenza admissions can be an outlier relative to the surrounding seasonal peak. The 7 long-lag origins rely entirely on this seasonal signal since recent data is 5+ months stale, so reducing its variance directly improves their contribution to overall MAE.",
      "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv (parse dates, sort ascending). 2. Compute gap_days = (target_end_date - last_observation_date).days. 3. If gap_days <= 28: prediction = float(last_observation_admissions) (persistence, same as direction 1). 4. If gap_days > 28: compute cand = target_end_date - 364 days. Define window as all observations where |obs_date - cand| <= 14 days. If window has ≥ 1 observation: prediction = float(mean of admissions in window). 5. Fallback: if no obs within 14 days, widen to 28 days and take mean; if still none, use overall median; if history empty, prediction = 0. 6. Clamp: if not finite or < 0, set to 0. 7. Write {\"prediction\": prediction} to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"],
        "expected": "Gap from last obs (2024-04-27) to target (2024-11-16) is 203 days > 28, so the seasonal branch activates. cand = 2023-11-17; the 14-day window [2023-11-03, 2023-12-01] captures 2023-11-18 (admissions=360). Prediction is the mean of all window observations, which includes 360 and any other rows in that range from the 83-row history."
      }
    }
  ]
}