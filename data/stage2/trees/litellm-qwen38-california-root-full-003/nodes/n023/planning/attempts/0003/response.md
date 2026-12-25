{
  "directions": [
    {
      "title": "Damped 4-week OLS trend for short-lag",
      "hypothesis": "When a short-lag origin has a sustained 4-week rise or fall with one noisy reversal, a damped OLS slope over the last 4 weekly observations captures momentum that the parent's two-difference rule discards; damping limits overshoot, so MAE should improve on active 14-day origins without changing long-lag behavior.",
      "rationale": "Parent MAE improved from 516 to 409 after adding trend, but the two-difference rule is brittle: in supplied short_lag the last four values 70,130,89,142 have OLS slope +17.5/week, while the last two differences -41 and +53 make parent output 142.",
      "implementation_instructions": "Read task.json and history.csv; keep rows with date <= issue_date, sort by date, and drop nonfinite admissions. Compute lag = (target_end_date - last_date).days. If lag <= 28: if at least 4 finite observations, take the last 4 dates/values; set x = (date - first_date).days / 7.0; if variance(x) > 0, slope = sum((x-mean(x))*(y-mean(y))) / sum((x-mean(x))**2), else slope=0. If abs(slope) > 10, prediction = last_value + 0.6*slope; otherwise prediction = last_value. If fewer than 4 finite observations, keep the parent short-lag rule: two-difference trend for 3 observations, mean of available values for 1-2, 0 for none. If lag > 28, keep the parent seasonal fallback unchanged. Clip to a finite nonnegative value and write prediction.json. Deterministic O(n) operations only.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-19",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Enters the short-lag branch. The last four rows 2024-10-19=70, 2024-10-26=130, 2024-11-02=89, 2024-11-09=142 give OLS slope 17.5, so prediction = 142 + 0.6*17.5 = 152.5."
      }
    },
    {
      "title": "Additive spring-shift adjustment for long-lag",
      "hypothesis": "For long-lag origins, the 52-week seasonal anchor discards the latest released early-season level. If the last released spring/early observation is higher or lower than the prior-year same spring, a damped additive shift to the seasonal anchor should reduce MAE on 161-203 day origins while staying close to parent when the shift is absent or missing.",
      "rationale": "Seven validation origins have lags 161-203 days, and fixed long_lag shows the seasonal anchor 2023-11-18=360 while the last released early-season row 2024-04-27=151 is far above prior-year 2023-04-29=26, a level shift the parent discards.",
      "implementation_instructions": "Read task.json and history.csv; keep rows with date <= issue_date, sort by date, and drop nonfinite admissions. If target_lag_days <= 28, keep the parent short-lag trend-aware logic. If target_lag_days > 28, first compute the seasonal anchor exactly as the parent does: nearest row to target_end_date - 364 days, nearest before/after mean when no row is within 14 days, day-of-year fallback for short history, and overall mean or 0 when no row exists. Let L be the last finite row. Let B be the row closest to L.date - 364 days. If B exists within 28 days of L.date - 364 days, prediction = anchor + 0.25 * (L.value - B.value); otherwise prediction = anchor. If the anchor is not finite, use the parent fallback anchor before applying the shift; if L or B is missing, do not shift; if no history exists, prediction = 0. No division is used in the shift, and the final value is clipped to a finite nonnegative number.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-04-29",
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "Enters the long-lag branch. Anchor is 2023-11-18=360, baseline is 2023-04-29=26, last is 2024-04-27=151, so prediction = 360 + 0.25*(151-26) = 391.25."
      }
    }
  ]
}