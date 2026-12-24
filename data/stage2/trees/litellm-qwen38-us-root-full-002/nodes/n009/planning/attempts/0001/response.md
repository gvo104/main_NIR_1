{
  "directions": [
    {
      "title": "Persistence for short lag and latest-season analogue for long lag",
      "hypothesis": "When target_lag_days is 14, the latest released level is a lower-variance forecast than a six-week OLS trend. When target is 161-203 days ahead, the same ISO week from the most recent completed season is a more relevant seasonal analogue than an unweighted multi-year mean. This should reduce MAE on the 28 short-lag origins and improve long-lag origins when the previous year is representative.",
      "rationale": "The fixed long_lag case provides 2023-11-18,3422 for target 2024-11-16 while the history also contains earlier years, so an unweighted multi-year average can dilute the latest available seasonal analogue.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date. Let n, last_date, last_val. If n==0 write 0. If n==1 write last_val. Else w=(target_end_date-last_date).days/7. If w<=4: prediction=last_val. If w>4: get target ISO week. For each calendar year present in history in descending order, compute the Saturday of that ISO week (Monday of ISO week 1 + (week-1) weeks + 5 days). Find the closest history date; if within 7 days, select that admissions value and stop. If no candidate exists, fallback to the median of admissions in the same calendar month as target_end_date if any, else overall median. Clip to >=0 and write finite JSON to ./working/prediction.json. Use only available rows; no future data.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "w=(2024-11-16-2024-04-27).days/7 approx 29 > 4; descending years: 2024 has no row within 7 days of 2024-11-16, but 2023-11-18 is within 0 days, so the latest-season analogue selects 3422 and prediction=3422."
      }
    },
    {
      "title": "Shrunken short-lag OLS trend with multi-year seasonal long-lag fallback",
      "hypothesis": "At 14-day lead, a six-week OLS slope contains onset direction, but extrapolating the full fitted line can overshoot. Replacing the parent forecast with the midpoint between the last observation and the OLS trend halves slope-driven error while retaining direction, expected to lower short-lag MAE on flat or noisy origins while keeping the parent multi-year seasonal average for long lag.",
      "rationale": "Parent MAE 6730 is worse than n000 persistence 6332 and n003 6423, and 28 of 35 validation origins use the parent's short-lag OLS branch, making unshrunken short-lag extrapolation a plausible source of degradation.",
      "implementation_instructions": "Read history and task; sort by date. If n==0 write 0; if n==1 write last_val. Compute w. If w<=4: m=min(6,n); y=last m admissions; x=0..m-1; fit OLS a,b; trend_pred=a+b*((m-1)+w); prediction=0.5*last_val+0.5*trend_pred; clip to >=0. If w>4: compute target ISO week; for each distinct year in history, compute Saturday of that ISO week, find closest history date, and include its admissions if within 7 days. If any values included, prediction=mean(values); else fallback to median of same calendar month as target if available, else overall median. Clip to >=0 and write finite JSON. Deterministic O(n) with standard library.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2024-10-26"
        ],
        "expected": "w=(2024-11-23-2024-11-09).days/7=2 uses short branch; last value is 2516 and the OLS trend on the six supplied recent rows is approx 2975.1, so the midpoint forecast is approx 2745.6 and lies between 2516 and 2975."
      }
    }
  ]
}