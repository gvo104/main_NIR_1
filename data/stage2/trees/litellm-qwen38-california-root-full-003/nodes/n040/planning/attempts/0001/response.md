{
  "directions": [
    {
      "title": "Short-lag seasonal-ratio persistence",
      "hypothesis": "At 14-day lead times, the ratio of the prior-year target week to the prior-year week aligned with the last observation carries seasonal growth that pure persistence discards. Applying that ratio to the last observed admissions should lower MAE on the 28 short-lag origins when both prior-year dates are available, especially in November, and makes forecasts depend on origin-specific prior-year anchors rather than repeated last values.",
      "rationale": "The short_lag fixed input has last observed 2024-11-09=142, target-364=2023-11-25=459, and last_observed-364=2023-11-11=231, so the parent's persistence branch ignores directly released seasonal evidence.",
      "implementation_instructions": "Keep parent I/O and sorting. Compute last_date, last_y, and target_lag_days. For target_lag_days <= 28, define anchor_value(anchor): if a history date exactly equals anchor, return that admissions value; otherwise, if rows exist within 14 calendar days of anchor, return their mean; otherwise return None. Let target_anchor=target_end_date-364 days and last_anchor=last_date-364 days. If target_value is finite and last_value is finite and last_value > 0, set prediction = last_y * target_value / last_value. If last_value is missing or zero, set prediction = 0.5*(last_y + target_value) when target_value is finite, else last_y. If any value is nonfinite, set prediction = last_y. Then clip to zero. For target_lag_days > 28, leave the parent long-lag branch unchanged. This provides a zero-denominator fallback and uses only released history rows.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "target_lag_days=14 selects the modified short-lag branch; exact anchors give 459 and 231, so prediction = 142*459/231 approx 282.16, finite and nonnegative."
      }
    },
    {
      "title": "Long-lag nearest 52-week seasonal repeat",
      "hypothesis": "For stale long-lag origins (161-203 days), the most directly available winter signal is the nearest observation to the same week in the most recent prior year. Replacing the parent's parametric/fallback long-lag estimate with a 52-week seasonal repeat should reduce trend-extrapolation error and avoid repeated averages by tying the forecast to the target date's exact prior-year week.",
      "rationale": "The long_lag fixed input has target_lag_days=203, n=83, and an exact prior-year target week 2023-11-18=360, 364 days before 2024-11-16, showing a date-specific seasonal value is available that the parent's unweighted multi-year fallback can dilute.",
      "implementation_instructions": "Keep parent I/O and sorting. Compute target_lag_days. For target_lag_days > 28, iterate k=1,2,3,4,5 and set anchor=target_end_date-364*k days; stop if anchor+14 days is before the first observed date. For each k, if a history date exactly equals anchor, use that admissions value as prediction and stop. Otherwise, among rows within 14 calendar days of anchor, choose the row with minimum absolute distance; if tied, choose the earlier date; use its value and stop. If no row is found for any k, fall back to the parent multi-year seasonal average (unweighted mean of rows within 14 days of target-364*k), and if that set is empty use mean(admissions), or 0.0 if history is empty. For target_lag_days <= 28, leave the parent persistence branch unchanged. Clip the final prediction to nonnegative and replace nonfinite values with the fallback mean.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "target_lag_days=203 and n=83 select the long-lag branch; k=1 anchor 2023-11-18 is exact with value 360, so the seasonal-repeat branch returns 360, finite and nonnegative."
      }
    }
  ]
}