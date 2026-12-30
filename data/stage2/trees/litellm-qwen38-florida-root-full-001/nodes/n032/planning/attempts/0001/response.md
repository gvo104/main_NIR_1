{
  "directions": [
    {
      "title": "Seasonal-naive long-lag forecast",
      "hypothesis": "When the latest observation is >60 days before target_end_date, the 52-week-prior week is a same-season signal while the latest value is stale. Using the nearest 52-week-prior observation alone instead of a 50/50 blend should reduce bias toward the stale level and lower MAE on the seven long-lag origins.",
      "rationale": "In long_lag, the last row is 2024-04-27 with 266, but the target 2024-11-16 has a prior-year week 2023-11-18 with 652, showing the last value is from a different season.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates; keep rows with date <= issue_date. Create ./working if needed. If no rows, write 0.0. Set last_date to max date, last_value to its admissions, gap=(target_end_date-last_date).days. If gap <= 60, pred=last_value. Else analogue_target=target_end_date - 364 days; choose the observation with minimum absolute date difference to analogue_target, breaking ties by earlier date. If that min difference <=14 days, pred=chosen value; otherwise pred=median(admissions), or 0.0 if none. Clamp pred to >=0 and finite; if non-finite use 0.0. Write {\"prediction\": float(pred)} to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap=203, so long branch applies; nearest 52-week prior to 2024-11-16 is 2023-11-18 (2 days) with value 652, so prediction is 652.0."
      }
    },
    {
      "title": "Short-lag prior-year growth guard",
      "hypothesis": "For short 14-day gaps, pure persistence ignores prior-year seasonal acceleration. If the latest value is below the prior-year same-offset week and the prior-year target-week value grew >10%, scaling the latest value by the capped prior-year growth should reduce underestimation in growing weeks while leaving already-high values unchanged.",
      "rationale": "short_lag shows 2024-11-09=347, while prior-year offset 2023-11-11=462 and prior-year target-week 2023-11-25=701, a seasonal rise not captured by the last value alone.",
      "implementation_instructions": "Read task.json/history.csv; filter date <= issue_date; create ./working if needed; if empty write 0.0. Set last_date, last_value, gap. If gap > 60, keep the parent long rule: pred=0.5*last_value + 0.5*nearest 52-week-prior observation within 14 days, using overall median as the analogue fallback. If gap <= 60, start pred=last_value. If gap <= 21, find a_t nearest to target_end_date-364 days within 14 days and a_l nearest to last_date-364 days within 14 days, ties by earlier date. If both exist, a_l>0, last_value < a_l, and a_t > 1.1*a_l, set growth=min(max(a_t/a_l,1.0),1.25) and pred=last_value*growth; otherwise keep last_value. Clamp to >=0 finite; if non-finite use 0.0. Write prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "last=347, a_l=462, a_t=701; 347<462 and 701>508.2, growth 701/462 capped to 1.25, prediction=347*1.25=433.75."
      }
    }
  ]
}