{
  "directions": [
    {
      "title": "Prior-year same-week seasonal anchor",
      "hypothesis": "Influenza admissions are strongly seasonal, and the 52-week-prior target week is a released, date-specific signal that the last-observation parent discards. This should improve MAE especially on long-lag origins where the latest row is end-of-season and the parent would otherwise repeat the same level.",
      "rationale": "Parent's code uses only df.iloc[-1], which in long_lag is 2024-04-27=2337, while the available 52-week-prior target date 2023-11-18=3422 is released in calendar_rows.",
      "implementation_instructions": "Read task.json and history.csv. Parse date and admissions; keep finite rows with date <= issue_date. Let target = target_end_date. anchor_date = target - timedelta(weeks=52). If an exact date exists, prediction = its admissions. Otherwise choose the available date with minimum absolute day difference to anchor_date among rows within 7 days. If none, use the median admissions of available rows between target - 56 weeks and target - 48 weeks. If none, use the maximum-date row if available, else 0. Clip to >=0. No denominators are used; empty history returns 0. Write a finite nonnegative prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "anchor_date = 2024-11-16 - 52 weeks = 2023-11-18 exists with value 3422, so the exact branch yields prediction = 3422.0, not 2337."
      }
    },
    {
      "title": "Short-lag damped trend with seasonal fallback",
      "hypothesis": "For the 28 origins whose target is 14 days after the latest observation, recent weekly increments contain onset momentum that the parent discards. A damped linear trend should forecast above the last value when recent admissions are rising and below when falling. For long gaps, trend extrapolation is unreliable, so use the prior-year target-date anchor to avoid repeated end-of-season forecasts.",
      "rationale": "Parent's code uses only df.iloc[-1], so in short_lag it discards the visible rise from 2024-10-26=1070 through 2024-11-09=2516 toward target 2024-11-23.",
      "implementation_instructions": "Read and filter as above; sort by date. Let target = target_end_date. Compute seasonal_anchor: anchor_date = target - 52 weeks; use exact value, else nearest available within 7 days, else median of rows between target - 56 weeks and target - 48 weeks, else last value, else 0. Let last be the maximum-date row and gap_days = (target - last.date).days. If 0 < gap_days <= 21 and at least 3 rows have date >= last.date - 35 days, take the last up to 4 such rows. For consecutive pairs with delta_days > 0, slope_i = (y_i - y_prev) / (delta_days / 7.0); let s = median(slope_i). If s > 0 and finite, p = last.y + 0.8 * s * (gap_days / 7.0); use p if finite and p >= 0. If trend preconditions fail or p invalid, use seasonal_anchor. Skip zero delta_days; if no valid slope, use seasonal_anchor. Clip p >=0. Deterministic O(n).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "gap_days=14<=21 and the recent values 1070, 1440, 2516 are increasing, so the positive-slope trend branch is taken and prediction > 2516.0."
      }
    }
  ]
}