{
  "directions": [
    {
      "title": "Multi-year 52-week seasonal analog for long lag",
      "hypothesis": "When gap > 28, the parent's single prior-year ±14 window is a noisy, target-specific but easily repeated winter estimate. Using all released 52-week-offset matches around target_end_date across 2022 and 2023, weighted toward the nearest offset, should reduce long-lag MAE by averaging multiple seasonal cycles while making each target date produce a distinct forecast.",
      "rationale": "long_lag has last obs 2024-04-27, gap 203, and released 2023-11-18=360; parent uses only target-364, discarding other 52-week-offset November rows in the 83-row history.",
      "implementation_instructions": "Read task.json and history.csv, filter date <= issue_date, sort by date. If empty, prediction=0. Compute gap=(target_end_date-last_obs_date).days. If gap <=28, keep parent persistence. If gap >28: for y=1,2,3 while target_end_date-364*y >= first_date, candidate=target_end_date-364*y; add every row with abs(date-candidate)<=14 to pool with weight=0.5**(y-1). If pool empty, repeat with <=28. If still empty, fallback to overall median. If weighted sum >0, prediction=sum(weight*admissions)/sum(weight); else median. Clamp finite nonnegative. Zero-denominator fallback: if no pool rows or sum weights is 0, use median; if median is NaN, use 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18"
        ],
        "expected": "gap 203 > 28 takes the long-lag branch; 2023-11-18 equals 2024-11-16 minus 364 days, so it enters the weighted seasonal pool and the forecast is a weighted mean, not overall median."
      }
    },
    {
      "title": "Short-lag persistence plus prior-year transition correction",
      "hypothesis": "For gap <= 28, pure persistence ignores the historical change from the last-observation week to the target week, so forecasts can repeat the last value and miss seasonal turns. Adding a small clipped correction from the prior-year change between last_obs_date and target_end_date should improve short-lag MAE during rising/falling winter weeks while retaining the fresh last observation as the main level.",
      "rationale": "short_lag shows 2024-11-09=142 and released prior-year 2023-11-11=231 to 2023-11-25=459, a positive seasonal transition parent discards; ancestor n012 shows recent smoothing hurts, so the base remains persistence.",
      "implementation_instructions": "Read task.json and history.csv, filter date <= issue_date, sort. If empty, prediction=0. gap=(target_end_date-last_obs_date).days. If gap >28, keep parent long-lag branch. If gap <=28: base=last admissions. target_cand=target_end_date-364d; last_cand=last_obs_date-364d. For each candidate choose the nearest history date within 14 days, ties to earlier date; if none, within 28 days; if none, fallback to base. If both found, delta=target_value-last_value. adjustment=0.25*delta. cap=0.25*base if base>0 else 5.0; clip adjustment to [-cap,cap]. prediction=base+adjustment. If any value is NaN, skip correction and use base. Clamp finite nonnegative. Zero/missing fallback: missing prior-year candidate, empty history, or nonfinite result uses parent persistence or 0 if base is nonfinite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap 14 takes short branch; the 364-day prior-year target date is 2023-11-25=459 and the 364-day prior-year last-observation date is 2023-11-11=231, delta=228, clipped adjustment +35.5, prediction 177.5."
      }
    }
  ]
}