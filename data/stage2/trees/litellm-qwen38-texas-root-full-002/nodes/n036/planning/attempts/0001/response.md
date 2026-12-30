{
  "directions": [
    {
      "title": "Long-lag 52-week seasonal naive",
      "hypothesis": "For origins where target_end_date is more than 28 days after the latest released observation, persistence from a spring observation is seasonally mismatched to a winter target. Using the nearest released 52-week prior observation directly should reduce MAE on the long-lag origins when the prior-year winter level is transferable, while leaving short-lag origins unchanged.",
      "rationale": "The long_lag fixed input has latest released observation 2024-04-27 with admissions 150, target 2024-11-16, and a supplied calendar row 2023-11-18 with admissions 373, which is the 52-week prior target week.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort ascending, and keep only rows with date <= min(issue_date, target_end_date). If no rows remain, write prediction 0.0. Let last_value be the admissions of the final row and lag_days = (target_end_date - last_date).days. If lag_days <= 28, use the parent persistence prediction last_value. For lag_days > 28, form anchor = target_end_date - 52*7 days and select the released row with date closest to anchor; accept it only if its absolute date difference from anchor is <= 7 days and its admissions value is finite and nonnegative. If accepted, prediction = candidate admissions; otherwise prediction = last_value. No learned training, no denominators, and no future rows are used. Finally, if prediction is not finite or is negative, set it to 0.0 and write the required JSON object to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "lag_days=203 > 28, so the long-lag branch is used; anchor target-364d=2023-11-18 is present, so prediction=373.0."
      }
    },
    {
      "title": "Short-lag damped one-step momentum",
      "hypothesis": "For short-lag origins where target_end_date is within 28 days of the latest observation, the most recent one-week change contains momentum signal. Adding 25% of that one-step change to the latest value should reduce error when the series is accelerating or decelerating, with less overextrapolation than the 6-week trend ancestor.",
      "rationale": "The short_lag fixed input has recent rows 2024-11-02 with admissions 95 and 2024-11-09 with admissions 182, a one-week increase that the parent persistence forecast ignores.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort ascending, and keep only rows with date <= min(issue_date, target_end_date). If no rows remain, write prediction 0.0. Let last_value be the final admissions and lag_days = (target_end_date - last_date).days. If lag_days > 28 or there are fewer than 2 finite nonnegative rows, use persistence: prediction = last_value (or 0.0 if no valid row). Otherwise let y1 be the final admissions and y0 be the immediately previous admissions, delta = y1 - y0, and prediction = y1 + 0.25 * delta. If y0 is missing or nonfinite, fall back to y1; if y1 is nonfinite, use the last finite nonnegative observation, else 0.0. No learned training or denominators are used. Clamp the final value to 0.0 if nonfinite or negative, and write the required JSON object to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02"
        ],
        "expected": "lag_days=14 <= 28, so the short-lag momentum branch is used; prediction = 182 + 0.25*(182-95) = 203.75."
      }
    }
  ]
}