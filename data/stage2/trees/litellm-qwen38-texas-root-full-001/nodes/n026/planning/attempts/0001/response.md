{
  "directions": [
    {
      "title": "Short-lag seasonal-ratio persistence",
      "hypothesis": "When the latest observation is within 28 days of target_end_date, the prior-year week-to-week change between the target week and the last observed week is a short-horizon seasonal signal. Multiplying the current last observation by this ratio should reduce underprediction in rising short-lag flu weeks and make the forecast vary with target week instead of repeating the last value.",
      "rationale": "The short_lag case has last observation 182 on 2024-11-09 and prior-year values 427 on 2023-11-11 and 534 on 2023-11-25, so the discarded seasonal ratio is 534/427, about 1.25, while the parent would output only 182.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse date, keep rows with date <= issue_date, sort by date. If no rows remain or the last admission is missing, write 0.0. Let d be the last date and v the last admission. If (target_end_date - d).days > 28, set prediction = max(0.0, v). Otherwise find s_t among filtered rows closest to target_end_date - 364 days and s_b closest to d - 364 days; use exact dates when present, choose the earlier date on ties, and treat a match as missing if farther than 7 days. If either s_t or s_b is missing or s_b <= 0, set prediction = max(0.0, v). Otherwise ratio = min(2.0, max(0.5, s_t / s_b)) and prediction = max(0.0, v * ratio). Write a finite nonnegative number to ./working/prediction.json. All lookups use only rows already filtered by issue_date, so no future observations are used.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "gap=14 <= 28; s_t=534 on 2023-11-25 and s_b=427 on 2023-11-11; prediction=max(0, 182*534/427) about 227.6, not parent 182."
      }
    },
    {
      "title": "Long-lag clipped seasonal-ratio persistence",
      "hypothesis": "When the latest observation is more than 28 days before target_end_date, the seven long-lag origins would otherwise repeat stale spring persistence values. A clipped prior-year target-to-base ratio adds target-date dependence while limiting the overprediction observed with raw seasonal persistence, expected to reduce repeated long-lag forecasts and possibly lower MAE on those origins.",
      "rationale": "The long_lag case has last observation 150 on 2024-04-27, prior-year target-week 373 on 2023-11-18, and prior-year base-week 110 on 2023-04-29; the raw ratio 373/110 is about 3.39, while ancestor n005 raw seasonal persistence increased MAE, so the ratio needs a cap.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse date, keep rows with date <= issue_date, sort by date. If no rows remain or the last admission is missing, write 0.0. Let d be the last date and v the last admission. If (target_end_date - d).days <= 28, set prediction = max(0.0, v). Otherwise find s_t among filtered rows closest to target_end_date - 364 days and s_b closest to d - 364 days; use exact dates when present, choose the earlier date on ties, and treat a match as missing if farther than 7 days. If either s_t or s_b is missing or s_b <= 0, set prediction = max(0.0, v). Otherwise multiplier = min(1.5, max(0.5, s_t / s_b)) and prediction = max(0.0, v * multiplier). Write a finite nonnegative number to ./working/prediction.json. The 1.5 cap keeps the seasonal uplift bounded, and all lookups use only rows filtered by issue_date.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap=203 > 28; s_t=373 on 2023-11-18 and s_b=110 on 2023-04-29; ratio clipped to 1.5; prediction=max(0, 150*1.5)=225.0, not repeated parent 150."
      }
    }
  ]
}