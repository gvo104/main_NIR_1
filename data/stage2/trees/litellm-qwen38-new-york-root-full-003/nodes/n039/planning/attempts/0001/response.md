{
  "directions": [
    {
      "title": "Pure seasonal analogue for long-lag",
      "hypothesis": "Removing the sinusoid blend from the long-lag branch and using only the closest seasonal analogue will reduce MAE on the 7 long-lag origins, because the sinusoid fitted on Oct-Apr data is poorly calibrated for November targets and the blend pulls the forecast away from the true seasonal level.",
      "rationale": "n018 (pure persistence + pure analogue, MAE 349.74) outperformed n039 (persistence + sinusoid-analogue blend, MAE 381.58) by 32 points, directly showing the sinusoid blend is harmful on long-lag origins.",
      "implementation_instructions": "1. Read task.json for target_end_date. Read history.csv, sort by date. 2. If n < 1, predict 0. 3. Compute gap_days = (target_end_date - last_obs_date).days. 4. If gap_days <= 21: pred = last observed admissions (unchanged). 5. If gap_days > 21: compute target_last_year = target_end_date - 365 days. Find the observation in history whose date is closest to target_last_year. If within ±21 days: pred = that observation's admissions value. If not within ±21 days, widen to ±35 days. If still not found, fall back to the parent's sinusoid_pred (one-harmonic if n>=52, two-harmonic if n>=100, closest-to-target-365 if n<52). 6. Clip to max(0, pred). Write prediction.json. Fallback for zero denominators: not applicable here since no division is used in the analogue branch.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18"],
        "expected": "prediction equals 123 (the pure analogue value from 2023-11-18), not a 50/50 blend with the sinusoid"
      }
    },
    {
      "title": "Seasonal-ratio adjusted persistence for short-lag",
      "hypothesis": "Scaling the last observation by the ratio of last year's target-week value to last year's value at the same relative position as the last observation will improve short-lag forecasts when the season is ramping up or down, because it projects the current level forward using last year's intra-season shape rather than assuming flat persistence over 14 days.",
      "rationale": "In the short_lag case, recent values show a clear upward trend (7, 0, 5, 7, 15, 55) while last year progressed from 88 (Nov 11) to 178 (Nov 25), a ratio of ~2x. Pure persistence (55) ignores this seasonal acceleration and likely under-predicts the target week.",
      "implementation_instructions": "1. Read task.json for target_end_date. Read history.csv, sort by date. 2. If n < 1, predict 0. 3. Compute gap_days = (target_end_date - last_obs_date).days. 4. If gap_days > 21: use pure seasonal analogue (closest obs to target-365 within ±21 days; if none, sinusoid fallback as in parent). 5. If gap_days <= 21: (a) Compute last_obs_date and last_obs_value. (b) Find obs_a: closest observation to (last_obs_date - 365 days) within ±14 days. (c) Find obs_b: closest observation to (target_end_date - 365 days) within ±14 days. (d) If both found and obs_a_value > 0: ratio = obs_b_value / obs_a_value; pred = last_obs_value * ratio. (e) If either not found or obs_a_value == 0: pred = last_obs_value (pure persistence fallback). 6. Clip to max(0, pred). Write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-11", "2023-11-25"],
        "expected": "prediction is approximately 55 * (178/88) ≈ 111, which is greater than 55 (pure persistence), reflecting the seasonal-ratio upward adjustment"
      }
    }
  ]
}