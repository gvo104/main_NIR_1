{
  "directions": [
    {
      "title": "Spring-intensity-adjusted 52-week analogue for long-lag origins",
      "hypothesis": "For origins whose latest observation is more than 100 days before target, the latest spring level is available but from a different season. The relative level of the latest spring week versus last year's same spring week can indicate whether this fall will be stronger or weaker than last year's same-week analogue. Multiplying the 52-week analogue by a clipped latest spring intensity ratio should reduce MAE on the 7 long-lag origins when the spring deviation persists into fall, while direct-analogue fallback preserves safety.",
      "rationale": "The long_lag case has latest released rows in 2024 spring, including 2024-04-27=150, while target_end_date is 2024-11-16. The published 52-week analogue 2023-11-18=373 and the same-calendar spring reference 2023-04-29=110 are available, showing the parent's direct analogue discards a usable current-season intensity signal.",
      "implementation_instructions": "Read task.json and history.csv, filter rows to date <= issue_date, and sort by date. Compute lag_days = target_end_date - last_observed_date. Keep the parent behavior for lag_days <= 100. For lag_days > 100: set d0 = target_end_date - 364 days and base = find_value_at_date(d0, 14 days), choosing the closest row deterministically. If base is missing, prediction = mean of the last 3 admissions, or 0 if none. Otherwise take the latest observed week, now = its admissions, prior_date = last_observed_date - 364 days, and prior = find_value_at_date(prior_date, 14 days). If prior is missing, prior <= 0, or now/prior is nonfinite, prediction = base. Otherwise ratio = now / prior, clip ratio to [0.25, 4.0], and prediction = base * clipped_ratio. Ensure the final prediction is finite and nonnegative, writing the required JSON. Runtime is trivial and deterministic.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "long_lag enters the lag>100 branch, finds base 2023-11-18=373, uses latest 2024-04-27=150 and prior 2023-04-29=110, and returns 373*(150/110) approx 508.64, a finite nonnegative value."
      }
    },
    {
      "title": "Aligned one-week seasonal ratio for short-lag origins",
      "hypothesis": "For the 28 origins with a 14-day lag, the latest observation is one week before target. The historical step needed is last year's value at the latest observation's own calendar week to last year's target week, not a four-week step from d0-28 to d0. Aligning the seasonal ratio to the actual latest observation should reduce scaling bias and improve MAE on short-lag weeks by using the correct one-week seasonal increment.",
      "rationale": "The short_lag case has latest 2024-11-09=182, target 2024-11-23, and calendar rows 2023-11-11=427 and 2023-11-25=534. The parent's denominator d0-28 skips the last year's week corresponding to the actual latest observation, so the supplied data contain the aligned denominator needed for a one-week seasonal step.",
      "implementation_instructions": "Read task.json and history.csv, filter rows to date <= issue_date, and sort by date. Compute lag_days = target_end_date - last_observed_date. Keep the parent behavior for lag_days > 100. For lag_days <= 100: set d0 = target_end_date - 364 days, base = find_value_at_date(d0, 14 days), recent = last observed admissions, and aligned_denom_date = last_observed_date - 364 days, which is d0 - 14 for the 14-day validation origins. Set denom = find_value_at_date(aligned_denom_date, 14 days). If base is missing, prediction = mean of the last 3 admissions, or 0 if none. If denom is missing, denom <= 0, or base/denom is nonfinite, prediction = base if base is available, otherwise mean of the last 3 admissions. Otherwise ratio = base / denom, clip ratio to [0.25, 4.0], and prediction = recent * clipped_ratio. Ensure the final prediction is finite and nonnegative, writing the required JSON. Runtime is trivial and deterministic.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short_lag enters the lag<=100 branch, uses recent 2024-11-09=182, base 2023-11-25=534, and aligned denominator 2023-11-11=427, returning 182*(534/427) approx 227.61, a finite nonnegative value."
      }
    }
  ]
}