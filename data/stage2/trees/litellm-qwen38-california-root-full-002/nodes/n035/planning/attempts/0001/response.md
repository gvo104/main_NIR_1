{
  "directions": [
    {
      "title": "Short-lag seasonally scaled persistence",
      "hypothesis": "For the 28 origins with a 14-day lag, the parent repeats the latest admission count whenever the latest release is unchanged. The prior flu season's week-over-week change from the same prior-year week to the target week encodes the seasonal ramp. Applying a damped version of that prior-year ratio to the current last observation should improve forecasts when the season is growing or declining and make predictions depend on target_end_date, especially in fall/winter ramps.",
      "rationale": "The supplied short_lag case has last row 2024-11-09=142, prior-year same-week 2023-11-11=231, and prior-year target week 2023-11-25=459. The parent outputs 142 and discards the large prior-year seasonal increase, while the planning diagnostic flags repeated predictions from n002. A target-date-dependent seasonal adjustment addresses that weakness without averaging noisy recent weeks, which n016 showed harmful.",
      "implementation_instructions": "Read history.csv and task.json; parse dates; keep finite admissions and date <= issue_date. Let last_date/last_val be the final row and gap = (target_end_date - last_date).days. If gap <= 28, compute target_analogue = target_end_date - 364 days and last_analogue = last_date - 364 days. For each analogue, select rows within +/-14 days and take the nearest date, ties to earlier date, as prior_target and prior_last. If prior_last is finite and > 1e-9 and prior_target is finite, set r = prior_target / prior_last, clip r to [0.5, 2.0], and forecast = last_val * (0.5 + 0.5 * r). If prior_last is missing or zero but prior_target is available, use forecast = 0.75 * last_val + 0.25 * prior_target. If no prior-year row is available, use last_val. If gap > 28, leave the parent long-lag branch unchanged. Finally clip to 0, replace nonfinite values with last_val or 0, and write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap=14 enters the short branch; prior_last=231 and prior_target=459, so prediction = 142 * (0.5 + 0.5 * 459 / 231) = 212.08 approximately."
      }
    },
    {
      "title": "Long-lag level-shifted seasonal analogue",
      "hypothesis": "For long-lag origins, the parent uses only the nearest prior-year week for target_end_date and discards the current-year spring level available as the latest observation. If the current spring level is above the same prior-year spring week, the prior-year fall analogue is likely biased low for the current season. Adding a damped difference between current and prior spring levels should reduce year-to-year bias while preserving the seasonal analogue as the main anchor.",
      "rationale": "The supplied long_lag case has target_end_date 2024-11-16, nearest prior-year target week 2023-11-18=360, latest observation 2024-04-27=151, and matching prior spring week 2023-04-29=26. The parent predicts 360, ignoring that the current spring level is far higher than the prior spring level. n007 shows widening the prior-year seasonal window changed MAE only slightly, so a different discarded signal, current-year level, is a more targeted change.",
      "implementation_instructions": "Read history.csv and task.json; parse dates; keep finite admissions and date <= issue_date. Let last_date/last_val be the final row and gap = (target_end_date - last_date).days. If gap > 28, compute seasonal_analogue_date = target_end_date - 364 days and select the nearest history row within +/-14 days, ties to earlier date, as S. If S is missing, fall back to the parent long-lag fallback (median of last 4 values, then last_val, then 0). Compute prior_spring_date = last_date - 364 days and select the nearest history row within +/-14 days as P; if P is missing or nonfinite, use forecast = S. Otherwise set C = last_val and forecast = S + 0.25 * (C - P). If C is nonfinite, use S. If gap <= 28, leave the parent short-lag branch unchanged. Clip to 0, replace nonfinite values with the parent fallback or 0, and write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "gap=203 enters the long branch; S=360, C=151, P=26, so prediction = 360 + 0.25 * (151 - 26) = 391.25."
      }
    }
  ]
}