{
  "directions": [
    {
      "title": "Long-lag shrinkage seasonal ratio",
      "hypothesis": "For target_lag_days > 28, the parent's unshrunk YoY scale from the last observed season can be extreme because the last observation is months before the target. Blending the raw scale toward 1 and using a median of available same-date prior-year anchors should reduce large over- or underpredictions on the 7 long-lag origins without changing short-lag behavior.",
      "rationale": "In long_lag, the last observation 2024-04-27 is 2337, the prior-year same date 2023-04-29 is 909, giving raw scale about 2.57, while the 2023-11-18 analogue is 3422; the parent's uniform ratio would extrapolate that spring ratio to the target season.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv exactly as the parent. Compute lag_days=(target_end_date-last_observed_date).days. If lag_days<=28, keep the parent output unchanged. If lag_days>28: (1) find anchor candidates at target_end_date-364*k for k=1,2,3 using exact match or +/-7 days; use their median, or use the parent analogue fallback chain if no candidates exist. (2) Find prior_year_value at last_observed_date-364 using exact match or +/-7 days. If prior_year_value is finite and >0, raw_scale=last_obs_value/prior_year_value; otherwise raw_scale=1. (3) Clip raw_scale to [0.5,3.0] and set scale=0.5+0.5*raw_scale. (4) prediction=anchor*scale, clamped to finite nonnegative. Fallbacks: empty history writes 0.0; missing anchor uses parent find_analogue_value; missing or zero prior denominator uses raw_scale=1; nonfinite output uses 0.0. Runtime is linear in history length and deterministic.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "lag_days=203 enters the long branch; anchor median includes 2023-11-18=3422; scale=(1+2337/909)/2 about 1.79; prediction finite nonnegative."
      }
    },
    {
      "title": "Short-lag clipped recent momentum",
      "hypothesis": "For target_lag_days <= 28, the parent uses only the last observation's YoY ratio and discards the most recent weekly trajectory. Multiplying the parent seasonal-ratio estimate by a clipped factor from the last three observations should capture rapid increases or decreases at short lead times and reduce MAE on the 28 short-lag origins.",
      "rationale": "short_lag recent rows show 2024-10-26=1070, 2024-11-02=1440, and 2024-11-09=2516, a steep rise that the parent's single-value ratio from 2516 to 2023-11-11=2776 does not separately encode.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Compute the parent prediction unchanged: analogue at target_end_date-364 with the parent fallback chain, prior-year value for last_observed_date-364, and prediction=analogue*(last_obs_value/prior_year_value) when prior_year_value>0, else analogue. Compute lag_days=(target_end_date-last_observed_date).days. If lag_days<=28 and at least three final rows exist: let last be the final admissions value and prev2 be the two prior admissions values. Use only positive prev2 values; if none are positive, set factor=1. Otherwise factor_raw=last/median(prev2_positive). Clip factor_raw to [0.8,1.25] and set prediction=parent_prediction*factor. If lag_days>28, fewer than three rows exist, or factor is nonfinite, use factor=1. Clamp the final prediction to finite nonnegative. Zero-denominator fallback is factor=1. Runtime is linear and deterministic.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2024-10-26"
        ],
        "expected": "lag_days=14 enters the short branch; raw factor=2516/median(1440,1070) about 2.12 is clipped to 1.25; output=parent estimate*1.25 and is finite nonnegative."
      }
    }
  ]
}