{
  "directions": [
    {
      "title": "Short-lead persistence with stale seasonal fallback",
      "hypothesis": "The latest released weekly admissions is the strongest one-week-ahead signal when the target is only 14 days after the last observation. Using it directly should lower MAE on the 28 short-lag origins by preserving abrupt seasonal starts that the parent's 28-day EWMA and seasonal ratio smooth away. For stale origins, fall back to the prior-year same-calendar week.",
      "rationale": "The validation set contains 28 origins with a 14-day latest-observation-to-target lag, and the persistence baseline n000 has MAE 407.74, below the parent's 929.82.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, keep rows with date <= issue_date, and sort ascending. If empty, write 0.0. Let last_date and last_value be the final row. Compute lag_days = max(0, (target_end_date - last_date).days). If lag_days <= 28: prediction = last_value; if last_value is not finite or negative, use the median of admissions. Otherwise: choose the row closest to target_end_date - 364 days within 21 days, earliest on a tie; if none, choose the row closest to target_end_date - 728 days within 21 days; if none, use the median of admissions. If prediction is not finite or negative, replace it by the median if available, else 0.0. Write a finite nonnegative float to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "With last row 2024-11-09=347 and target_end_date 2024-11-23, lag_days=14, so the short-lead branch is taken and the forecast is exactly 347."
      }
    },
    {
      "title": "Calendar seasonal anchor with same-season adjustment gate",
      "hypothesis": "When the latest observation is far from target_end_date, the appropriate level is the prior-year value at the target calendar week, not the current seasonal level scaled by a spring-to-winter ratio. Using that anchor should reduce MAE on the 7 long-lag origins, while a damped same-season adjustment can refine short-lag origins when recent same-season data exist.",
      "rationale": "In long_lag the latest observation is 2024-04-27=266, target_end_date is 2024-11-16, and the prior-year target-week row is 2023-11-18=652, whereas the parent's ratio denominator is 2023-04-29=137.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, keep rows with date <= issue_date, and sort ascending. If empty, write 0.0. Set anchor_date = target_end_date - 364 days; choose A as the row closest to anchor_date within 21 days, earliest on a tie. If none, choose the row closest to anchor_date - 364 days within 21 days; if none, set A = median and has_anchor=False. Let last_date be the final row and lag_days = max(0, (target_end_date - last_date).days). Set adj=1.0. If has_anchor and lag_days <= 70: current_recent = median of the last up to 8 rows; prior_recent = median of rows within 7 days of the selected anchor row date; if prior_recent is finite and > 0, adj = cap(1 + 0.5 * (current_recent / prior_recent - 1), 0.6, 1.6); if prior_recent is zero or missing, keep adj=1.0. If lag_days <= 28: prediction = 0.5 * last_value + 0.5 * A * adj using only finite terms; if no finite term exists, prediction=0.0. Otherwise: prediction = A * adj if A is finite, else last_value if finite, else median, else 0.0. Replace nonfinite or negative values with 0.0 and write a finite nonnegative float.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "lag_days=203 disables the same-season adjustment; the anchor nearest target_end_date - 364 days is 2023-11-18=652, so the forecast is 652 and 2023-04-29=137 is not used as a denominator."
      }
    }
  ]
}