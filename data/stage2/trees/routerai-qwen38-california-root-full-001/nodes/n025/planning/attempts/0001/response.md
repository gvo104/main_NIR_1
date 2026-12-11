{
  "directions": [
    {
      "title": "Plain seasonal median for long-lag origins",
      "hypothesis": "The damped ratio scaling (power 0.3, clamped to [0.5, 3.0]) inflates long-lag predictions by multiplying the seasonal baseline by up to 1.39×. Removing this scaling and using the raw seasonal median should reduce MAE from ~522.5 toward the n011 level of ~515.6, a gain of ~7 MAE points concentrated on the 7 long-lag origins.",
      "rationale": "Ancestor n011 (seasonal median without ratio scaling) achieved MAE 515.63, which is 6.9 points better than the parent n025 (522.52). The only difference between n011 and n025 is the damped ratio scaling step, identifying it as the source of degradation.",
      "implementation_instructions": "Read task.json for target_end_date. Read history.csv, sort by date. Compute gap_days = (target_end_date - last_obs_date).days. If gap_days <= 28: prediction = last observation value (persistence). If gap_days > 28: compute cand = target_end_date - 364 days. Find all history rows with |date - cand| <= 14 days. If count >= 1: prediction = median of those admissions. If count == 0: expand to ±28 days; if still 0, use overall median of all admissions. Clamp prediction to max(0, prediction). Ensure finite. Write to ./working/prediction.json. No ratio computation, no scaling, no prior_season_median needed. Fallback: if history is empty, prediction = 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-20"],
        "expected": "prediction equals the median of all history rows within ±14 days of 2023-11-19 (target_end 2024-11-16 minus 364 days); no multiplicative ratio is applied, so the output is the raw seasonal median rather than a scaled value"
      }
    },
    {
      "title": "Seasonal-persistence convex blend for long-lag origins",
      "hypothesis": "For long-lag origins, the prior-year seasonal median captures the expected November level while the last observation (from spring) reflects the current season's absolute intensity. A convex blend 0.75×seasonal + 0.25×last_obs hedges between the two signals, reducing variance when the prior-year value is an outlier relative to the current season's trajectory. Expected MAE improvement of 2-5 points over the plain seasonal median on the 7 long-lag origins.",
      "rationale": "For the long_lag fixed input, the last observation is 151 (2024-04-27) and the calendar row 2023-11-18 shows 360. The pure seasonal median (~360-460) may overestimate if the 2024-25 season is weaker than 2023-24, while pure persistence (151) underestimates the November peak. A 75/25 blend (~300-360) provides a more robust central estimate.",
      "implementation_instructions": "Read task.json for target_end_date. Read history.csv, sort by date. Compute gap_days = (target_end_date - last_obs_date).days. If gap_days <= 28: prediction = last observation value (persistence). If gap_days > 28: (1) Compute seasonal_baseline: cand = target_end_date - 364 days; find rows with |date - cand| <= 14 days; if count >= 1, seasonal_baseline = median of those admissions; else expand to ±28 days; else use overall median. (2) last_val = last observation's admissions. (3) prediction = 0.75 * seasonal_baseline + 0.25 * last_val. (4) Clamp to max(0, prediction). Ensure finite. Write to ./working/prediction.json. Fallback: if history is empty, prediction = 0.0. If seasonal_baseline is 0 (no prior-year data), fall back to last_val alone.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2024-03-30"],
        "expected": "prediction equals 0.75 * seasonal_baseline + 0.25 * 151 (the last observation on 2024-04-27); with seasonal_baseline derived from rows near 2023-11-19, the output should fall between 151 and the seasonal median, specifically in the range ~250-360"
      }
    }
  ]
}