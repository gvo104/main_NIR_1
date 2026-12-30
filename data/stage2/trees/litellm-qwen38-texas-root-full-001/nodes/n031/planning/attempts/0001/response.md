{
  "directions": [
    {
      "title": "Target-local seasonal slope",
      "hypothesis": "Use the seasonal slope immediately before last year's target date rather than the slope aligned to the last observation date. This should recover the lower ancestor n006 aggregate MAE by leaving the 14-day short-lag origins effectively unchanged and by avoiding spring-to-fall scaling when the last observation is 4-7 months before target.",
      "rationale": "Ancestor n006 had MAE 335.90, lower than the selected parent MAE 361.91. The parent changes the denominator to last_obs_date - 364; in the fixed long_lag case that denominator is 2023-04-29=110, producing 150*373/110=508.64, while the best ancestor used the target-local previous-year neighborhood.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Filter rows to date <= issue_date and sort by date. If empty, write 0. Compute target_end_date, recent = last admission, last_obs_date = last date. A = target_end_date - 364 days. analogue = admissions at A, exact first then nearest within 14 days. Denominator target = A - 14 days. Search only rows with dates in [A-21 days, A-7 days] and choose the date closest to A-14 days; if none, fallback denominator is None. If analogue is not None and denominator is not None and denominator > 0: prediction = recent * analogue / denominator. Else if analogue is not None: prediction = analogue. Else prediction = mean of last min(3, n) admissions. Clamp to finite nonnegative. This is O(n) and deterministic.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "Uses analogue 2023-11-25=534 and target-local denominator 2023-11-11=427; prediction = 182*534/427 = 227.6066."
      }
    },
    {
      "title": "Long-lag direct analogue guard",
      "hypothesis": "When the last released observation is more than 21 days before target_end_date, the current observation is from a different seasonal phase, so the direct 52-week analogue should be used instead of multiplying it by a long seasonal ratio. This should reduce over-extrapolation on the 161-203 day validation origins while leaving the 14-day origins on the parent ratio.",
      "rationale": "The fixed long_lag case has target_lag_days=203, last observation 2024-04-27=150, 52-week analogue 2023-11-18=373, and aligned denominator 2023-04-29=110. The parent's ratio would output 508.64, but the same-target-season anchor is 373. The validation lag distribution has only 14-day and 161-203-day origins, so a 21-day calendar-lag guard cleanly separates them.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Filter rows to date <= issue_date and sort. If empty, write 0. recent = last admission; last_obs_date = last date; lag_days = (target_end_date - last_obs_date).days. If lag_days <= 21, preserve the parent mechanism: A = target_end_date - 364 days; analogue = value at A ±14; aligned_ref = value at last_obs_date - 364 ±14; if analogue and aligned_ref > 0, prediction = recent*analogue/aligned_ref; else if pre_ref = value at target_end_date - 378 ±14 and pre_ref > 0 and analogue exists, use recent*analogue/pre_ref; else if analogue exists use analogue; else mean last 3. If lag_days > 21, use A = target_end_date - 364 days; if analogue exists prediction = analogue; else prediction = mean of last 3. Clamp to finite nonnegative. No future rows are used.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "Lag 203 > 21 triggers direct analogue; prediction = 373 from 2023-11-18, not 150*373/110=508.64 using 2023-04-29."
      }
    }
  ]
}