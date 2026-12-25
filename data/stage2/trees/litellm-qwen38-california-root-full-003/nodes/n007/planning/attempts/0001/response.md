{
  "directions": [
    {
      "title": "Short-lag recent persistence with seasonal fallback",
      "hypothesis": "At the 14-day lead time, the latest released weekly admission is a direct measure of current-season level, and the ancestor path shows persistence (525.77 MAE) and recent trend (567.45 MAE) outperform the seasonal parent (900.33 MAE); using the latest value when the target is close should reduce MAE, especially across the 28 short-lag origins, while a seasonal fallback handles long gaps.",
      "rationale": "The fixed short_lag case has target_lag_days 14 and its last released row is 2024-11-09 with admissions 142, a recent signal that the seasonal parent does not use as the primary forecast.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and retain rows with date <= min(issue_date, target_end_date) so no future or unreleased rows are used. If no rows remain, write 0.0. Compute lag_days as target_end_date minus the maximum retained date. If lag_days <= 28, write the admission value of the latest retained row. Otherwise set target_ly = target_end_date - 364 days, collect retained rows within 14 days of target_ly, and write their median; if that set is empty, write the admission value of the retained row closest to target_ly. Use deterministic pandas/NumPy operations, and if the final value is nonfinite or negative, write 0.0. No division is used in the primary path, so a zero denominator cannot occur.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "lag_days=14 selects the short-lag branch, so the latest row 2024-11-09 with admissions 142 gives prediction 142.0."
      }
    },
    {
      "title": "Exact same-week-last-year anchor with recent fallback",
      "hypothesis": "For origins with 161-203 day gaps, recent spring observations do not cover the target flu-season week, so the exact same-week-last-year observation is the strongest released seasonal signal; checking the exact weekly calendar date before any ±14-day averaging should give a stable long-horizon anchor, while a short-lag recent fallback avoids forcing seasonal persistence at 14-day origins.",
      "rationale": "The fixed long_lag case has target_lag_days 203, latest row 2024-04-27 with admissions 151, and calendar row 2023-11-18 with admissions 360, which is exactly target_end_date minus 364 days and could be diluted by the parent's multi-week average.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and retain rows with date <= min(issue_date, target_end_date). If no rows remain, write 0.0. Compute lag_days as target_end_date minus the maximum retained date. If lag_days <= 28, write the admission value of the latest retained row. Otherwise set target_ly = target_end_date - 364 days; if any retained row has date exactly equal to target_ly, write the median of its admissions. If no exact date exists, collect retained rows within 14 days of target_ly and write their median; if that set is empty, write the admission value of the retained row closest to target_ly. Use deterministic operations, clamp nonfinite or negative results to 0.0, and use no division, so an empty set never creates a zero denominator.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "lag_days=203 selects the seasonal branch; target_ly is 2023-11-18, the exact anchor is present with admissions 360, so prediction is 360.0."
      }
    }
  ]
}