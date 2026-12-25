{
  "directions": [
    {
      "title": "Short-Gap Three-Week Median Persistence",
      "hypothesis": "On 14-day short-gap origins, using the median of the last three weekly observations instead of the last value should reduce MAE when recent admissions are noisy and nonmonotonic, because it damps a single-week spike or dip while remaining close to the current level.",
      "rationale": "short_lag recent rows show 2024-10-26=130, 2024-11-02=89, and 2024-11-09=142, a week-to-week reversal; trend n003 worsened MAE, indicating the last week is noisy rather than a stable rate.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json. Parse date, sort ascending, and keep rows with date <= issue_date. If n == 0, write 0.0. Let last_date and last_value be the final row. gap_days = (target_end_date - last_date).days. If gap_days <= 28 and n >= 3, forecast = median of the last three admissions values. Otherwise forecast = last_value. If selected values are NaN or Inf, replace them with 0 before computing; if n == 1 or 2, use the finite last value, or 0 if none. Clip to >=0, ensure finite, and write {\"prediction\": float} to ./working/prediction.json. Deterministic; no network.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2024-10-26"
        ],
        "expected": "gap=14 and n=111, so the short-gap branch uses median(142,89,130)=130.0."
      }
    },
    {
      "title": "Long-Gap Ten-Percent Prior-Year Same-Week Blend",
      "hypothesis": "When the latest observation is 150+ days before target and a prior-year same-week observation is available, moving 10% toward that seasonal value should reduce MAE on the 7 long-lag origins when the stale last value is modestly below the seasonal level, while limiting harm versus the 50/50 blend that increased MAE from 525.77 to 540.7.",
      "rationale": "long_lag supplies last observation 2024-04-27=151 and prior-year target-week 2023-11-18=360, while ancestor n042 showed removing the 50/50 seasonal blend improved MAE to the persistence level.",
      "implementation_instructions": "Read history and task. Parse dates, sort, keep date <= issue_date. If n == 0, write 0.0. last_value = final admissions, last_date = final date. gap_days = (target_end_date - last_date).days. If gap_days > 150: find the released row closest to target_end_date - 364 days; if none, try target_end_date - 365 days; accept a match within 7 days, tie choose earlier date. If a finite prior_value is found, forecast = 0.9*last_value + 0.1*prior_value. If no match or prior_value nonfinite, forecast = last_value. If last_value nonfinite, replace with 0 before blending. If gap_days <= 150, forecast = last_value. No denominators; zero matches fall back to persistence. Clip nonnegative, ensure finite, write prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap=203 and prior match 2023-11-18=360, so prediction = 0.9*151 + 0.1*360 = 171.9."
      }
    }
  ]
}