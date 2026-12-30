{
  "directions": [
    {
      "title": "Damped 4-week trend for short lag",
      "hypothesis": "For origins within 28 days of the latest observation, the parent's last value preserves current level but discards recent momentum. Adding a damped 4-week slope should reduce MAE when admissions are clearly rising or falling, while producing nearly the same persistence forecast when the slope is absent or flat, and it creates date-specific forecasts rather than sticky repeated values.",
      "rationale": "n001's 3-week mean MAE of 685.6 is much worse than n000 persistence MAE of 514.3, so averaging old levels is harmful, but the fixed short_lag recent rows show a positive 4-week change from 79 on 2024-10-12 to 182 on 2024-11-09, a momentum signal the parent's last-value branch discards.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Sort by date and keep only date <= target_end_date. If empty, prediction=0.0. Let last be the final row and lag=(target_end_date-last.date).days. If lag <= 28: find the row closest to last.date - 28 days, accepting it only if within 14 days. If no such row exists, prediction=last.admissions. If found, if (last.date-old.date).days == 0 set slope=0 to avoid a zero denominator; otherwise slope=(last.admissions-old.admissions)/((last.date-old.date).days/7). prediction=last.admissions + 0.5*slope. If lag > 28: use the parent's long rule, anchor=target_end_date-365 days, nearest row within 14 days, tie earlier; if none, use last.admissions. Clip prediction to >=0 and write {\"prediction\": prediction} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-12",
          "2024-11-09"
        ],
        "expected": "lag=14 uses short branch; old=79 on 2024-10-12, last=182 on 2024-11-09, slope=25.75/week, damped correction=12.875, prediction=194.875."
      }
    },
    {
      "title": "Persistence-primary seasonal long lag",
      "hypothesis": "For stale-history origins more than 28 days after the latest observation, the nearest prior-year week gives target-date-specific seasonality, but the parent uses it as the whole forecast. A 90/10 blend of latest value and prior-year should lower MAE by anchoring on the current level while retaining enough target-specific seasonal variation to avoid repeated fallback forecasts.",
      "rationale": "n000 persistence MAE of 514.29 is lower than the parent MAE of 529.8, indicating the parent's raw prior-year long branch is too heavy, while the fixed long_lag input still supplies a distinct prior-year observation 2023-11-18=373 for target 2024-11-16.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Sort by date and keep only date <= target_end_date. If empty, prediction=0.0. Let last be the final row and lag=(target_end_date-last.date).days. If lag <= 28, prediction=last.admissions. If lag > 28, anchor=target_end_date-365 days and find the nearest row to anchor within 14 days, tie earlier. If found, seasonal=row.admissions; otherwise seasonal=last.admissions. prediction=0.9*last.admissions + 0.1*seasonal. Clip prediction to >=0 and write {\"prediction\": prediction} to ./working/prediction.json. Fallbacks: no history gives 0; no seasonal row gives prediction=last.admissions.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "lag=203 uses long branch; last=150 on 2024-04-27, seasonal=373 on 2023-11-18, prediction=0.9*150 + 0.1*373 = 172.3."
      }
    }
  ]
}