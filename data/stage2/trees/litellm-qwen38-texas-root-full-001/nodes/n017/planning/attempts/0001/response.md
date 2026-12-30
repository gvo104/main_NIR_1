{
  "directions": [
    {
      "title": "Exact 52-Week Single-Week Analogue",
      "hypothesis": "Using the single observation exactly 52 weeks before the target captures the seasonal pattern without bias from averaging weeks at different points in the seasonal curve. Expected to match or beat n002's MAE of 470.77 by removing the ±14-day window averaging that mixes rising/falling phase values.",
      "rationale": "n002 (single 52-week analogue) achieved MAE 470.77, which is 18.5 points better than the parent's 489.31. The parent's ±14-day window averages weeks at different seasonal phases, introducing systematic bias when the season is in a steep rise or decline.",
      "implementation_instructions": "1. Read task.json for target_end_date and issue_date; read history.csv and filter to dates <= issue_date. 2. Compute d0 = target_end_date - 364 days. 3. Search for a row where date == d0 exactly. If found, prediction = that row's admissions. 4. If no exact match, find the row minimizing |date - d0| subject to |date - d0| <= 7 days. If found, prediction = that row's admissions. 5. If no row within 7 days, prediction = mean of the last min(4, len(df)) admissions values. 6. If df is empty, prediction = 0. 7. Clamp: if not finite or negative, set to 0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25"],
        "expected": "d0 = 2024-11-23 - 364d = 2023-11-25 exists in history with value 534, so prediction equals 534.0"
      }
    },
    {
      "title": "Ratio-Scaled 52-Week Analogue",
      "hypothesis": "Scaling the 52-week analogue by the ratio of the most recent observation to its own 52-week analogue captures year-to-year intensity changes. When the current season is running stronger (or weaker) than last year at a comparable point, the forecast is adjusted proportionally. Expected to reduce MAE on origins where current-season intensity deviates from the prior year.",
      "rationale": "The parent discards all current-season trajectory information, relying solely on last year's values. Flu seasons vary substantially in peak intensity year to year; the short_lag case shows recent admissions (182 on 2024-11-09) are only ~43% of the prior-year same-week value (427 on 2023-11-11), indicating a much weaker season that the parent's pure seasonal analogue would over-predict.",
      "implementation_instructions": "1. Read task.json and history.csv; filter to dates <= issue_date. 2. Compute d0 = target_end_date - 364 days. Find A: the admissions value at d0 (exact match), or nearest within ±7 days. If neither found, fall back to mean of last min(4, len(df)) values and skip to step 8. 3. Iterate observations from most recent to oldest. For each observation (date r, value R): compute r_analogue = r - 364 days. If a row exists at r_analogue with value R_a > 0, set ratio = R / R_a and break. 4. If a valid ratio is found, prediction = ratio * A. 5. If no valid ratio found (all analogues missing or zero), prediction = A. 6. If df is empty, prediction = 0. 7. Clamp: if not finite or negative, set to 0. 8. Write to ./working/prediction.json. Fallback for zero denominator: if R_a == 0, skip that observation and try the next most recent one.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "A = 534 (at 2023-11-25); most recent obs R = 182 (at 2024-11-09), its analogue R_a = 427 (at 2023-11-11); ratio = 182/427; prediction = (182/427)*534 ≈ 227.6"
      }
    }
  ]
}