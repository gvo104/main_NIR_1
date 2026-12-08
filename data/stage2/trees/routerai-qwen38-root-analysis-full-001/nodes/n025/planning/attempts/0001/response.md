{
  "directions": [
    {
      "title": "Short-lag blended seasonal-ratio analogue",
      "hypothesis": "For target_lag_days<=14, the target week's 52-week analogue and the ratio of the last observation to its own 52-week analogue contain seasonal phase and current intensity that persistence discards. Blending this estimate with persistence should reduce MAE on the 28 short-lag origins when the season is rising/falling or current-year intensity differs from last year, with minimal harm when analogues are missing because the blend falls back to persistence.",
      "rationale": "In the supplied short_lag case, 2024-11-09 is 2516, its 364-day analogue 2023-11-11 is 2776, and the target analogue 2023-11-25 is 4387, so raw persistence at 2516 ignores the higher target-phase seasonal value and the current/last-year intensity ratio.",
      "implementation_instructions": "Read task.json and history.csv; sort by date. If no rows output 0.0; if one row output its admissions. Compute last_date and target_lag_days=(target_end_date-last_date).days. For target_lag_days<=14: persist=last admissions. Locate target_analogue as the row closest to target_end_date-364 days and within 7 days; locate recent_analogue as the row closest to last_date-364 days and within 7 days. If both exist and recent_analogue>0, set R=clip(persist/recent_analogue,0.5,2.0) and seasonal=target_analogue*R; otherwise seasonal=persist. prediction=0.5*persist+0.5*seasonal. If prediction is nonfinite, use persist. For target_lag_days>14, keep the parent long-lag full-season ratio code unchanged. Finally force finite nonnegative output.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short_lag branch: persist=2516 from 2024-11-09; seasonal=4387*clip(2516/2776,0.5,2.0) approx 3975 using 2023-11-25 and 2023-11-11; prediction is 0.5*2516+0.5*seasonal approx 3246."
      }
    },
    {
      "title": "Long-lag shrink-clipped peak ratio",
      "hypothesis": "For target_lag_days>14, the last observed season is finished and its peak amplitude relative to the previous season is a more stable intensity signal than the parent's median of all weekly ratios. Applying a shrink-clipped peak ratio to the target's annual analogue should reduce MAE on the seven long-lag origins by removing over-scaling and low-denominator ratio noise, while the annual analogue anchor preserves the intended interface.",
      "rationale": "The parent's full-season ratio raised MAE to 6621.54 from 6235.57, with only seven target_lag_days>14 origins available, and the long_lag case contains target analogue 2023-11-18=3422 plus high completed-season values such as 2024-03-23=5911, supporting a peak-amplitude scale rather than a full-season median.",
      "implementation_instructions": "Read task.json and history.csv; sort by date. If no rows output 0.0; if one row output its admissions. Compute target_lag_days. For target_lag_days<=14 keep parent persistence. For target_lag_days>14 and n_rows>=55: A is admissions at the row closest to target_end_date-364 days and within 7 days; if no such row, use median fallback. A_date is its date. last_season rows: A_date <= date <= min(last_date, A_date+210d). prev_season rows: A_date-364d <= date <= min(last_date-364d, A_date-1d). peak_last and peak_prev are maxima. If peak_last>0 and peak_prev>0 and A>0: R=clip(peak_last/peak_prev,0.5,2.0); prediction=A*(0.5+0.5*R). If A<=0 or A missing, prediction=median of last 52 values if n_rows>=52 else median of all. If peak prerequisites fail, prediction=A if A>0 else the same median. For n_rows<55 use A if A>0 else median all as in parent. Force finite nonnegative output.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-03-23",
          "2024-04-27"
        ],
        "expected": "long_lag branch: A=3422 from 2023-11-18; last-season window 2023-11-18..2024-04-27 contains 2024-03-23=5911; if previous-season peak>0, prediction=3422*(0.5+0.5*clip(peak_last/peak_prev,0.5,2.0)), else 3422."
      }
    }
  ]
}