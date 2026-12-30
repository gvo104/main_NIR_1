{
  "directions": [
    {
      "title": "Shrink short-lag seasonal ratio toward persistence",
      "hypothesis": "The parent's short-lag multiplicative ratio can be overconfident when the prior-year denominator is small. Shrinking the ratio toward 1 should reduce MAE on the 28 one-week origins, especially in low-baseline ramp weeks, while still allowing a larger adjustment when the prior-year same-week value is substantial.",
      "rationale": "Parent MAE 283.61 is worse than n004's 265.09, and fixed short_lag has 2024-11-09=34, 2023-11-25=102, and 2023-11-11=54, so the unshrunken ratio forecast is 64.22, a large multiplier that may be noisy.",
      "implementation_instructions": "Read task.json and history.csv. Compute lag_days from last observation to target_end_date. If lag_days > 28, keep the parent's annual-analogue long-lag branch. If lag_days <= 28, set persistence=last admissions. Compute seasonal_target as the available observation closest to target_end_date-364d within +/-14d and seasonal_last as the closest to last_observed_date-364d within +/-14d; break ties by earlier date. If either is missing or seasonal_last == 0, forecast=persistence. Otherwise ratio=seasonal_target/seasonal_last. Compute dist_t and dist_l in days to the anchors, proximity=max(0.01, 1-min(dist_t,dist_l)/14), trust=seasonal_last/(seasonal_last+50)*proximity, multiplier=1+trust*(ratio-1), and forecast=persistence*multiplier. Clamp to max(0,forecast). If history is empty, forecast=0.0. Always write a finite nonnegative JSON prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "Short-lag branch runs; with 34, 102, and 54 the shrunk forecast is finite and strictly between 34 and 64.22."
      }
    },
    {
      "title": "Damped last-two-delta trend for short lag",
      "hypothesis": "When the final two weekly changes are positive, a damped recent slope captures onset acceleration discarded by persistence and a single seasonal ratio. This should reduce underprediction in rising short-lag origins, while the conditional fallback to persistence limits harm in flat or declining weeks.",
      "rationale": "Fixed short_lag recent rows show a clear rise: 2024-10-26=12, 2024-11-02=27, 2024-11-09=34, with positive deltas 15 and 7.",
      "implementation_instructions": "Read task.json and history.csv. Compute lag_days from last observation to target_end_date. If lag_days > 28, keep the parent's long-lag annual-analogue branch. If lag_days <= 28, let v be admissions sorted by date. If fewer than 3 rows, forecast=last value. Otherwise persistence=last value. If persistence >= 10, v[-1]-v[-2] > 0, and v[-2]-v[-3] > 0, set d1=v[-1]-v[-2], d2=v[-2]-v[-3], step=0.5*min((d1+d2)/2, persistence), and forecast=persistence+step. Else forecast=persistence. Clamp to max(0,forecast). If history is empty, forecast=0.0. Use only released history rows and no future observations.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Positive-trend branch runs on 12, 27, 34; prediction is 34 + 0.5*((34-27)+(27-12))/2 = 39.5."
      }
    }
  ]
}