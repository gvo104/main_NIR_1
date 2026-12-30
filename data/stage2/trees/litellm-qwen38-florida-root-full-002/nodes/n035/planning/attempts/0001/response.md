{
  "directions": [
    {
      "title": "Long-lag relative-seasonal persistence",
      "hypothesis": "For the seven 161-203-day origins, a 52-week additive ETS fitted on only about 83 weekly rows can collapse to a nearly constant multi-week forecast; scaling the last released level by the prior-year relative movement from the last-date season to the target-date season should make each long-lag target date produce a different finite forecast and reduce repeated stale long-lag predictions.",
      "rationale": "The fixed long_lag case contains last_value 266 on 2024-04-27, target-prior 652 on 2023-11-18, and last-prior 137 on 2023-04-29, so a target-date-dependent long-lag signal is available from released history even when the 52-week ETS cannot resolve the season.",
      "implementation_instructions": "Keep the same file input/output interface and preserve the parent short-lag branch for lag_days <= 28. For lag_days > 28: filter history to dates <= issue_date, let L be the last finite nonnegative admissions and last_date its date. Set target_52 = target_end_date - 364 days and last_52 = last_date - 364 days; if no history date is within 7 days, retry with 365 days. Find A_t at target_52 and A_l at last_52. If A_t is finite nonnegative and A_l is finite positive: s = A_t / A_l; clip s to [0.5, 4.0]; prediction = L * (1.0 + 0.25 * (s - 1.0)). If A_t is finite nonnegative but A_l is missing or zero, prediction = 0.5 * L + 0.5 * A_t. If A_t is missing, prediction = median of the last 8 finite nonnegative admissions; if that median is missing, use L. Clip to nonnegative and ensure finite. This uses only released rows and deterministic operations only.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "long-lag branch: A_t=652 from 2023-11-18, A_l=137 from 2023-04-29, L=266; s=4.76 clipped to 4, prediction=266*(1+0.25*(4-1))=465.5, a finite value not equal to the repeated last value 266."
      }
    },
    {
      "title": "Short-lag seasonal-ratio fallback to target prior-year level",
      "hypothesis": "For the 28 14-day origins, the parent short branch returns the last value whenever the prior-year denominator is missing, zero, or the ratio is outside [0.5, 2.0], which can repeat the same persistence forecast; using the target's own prior-year admissions as a fallback, or as a blended component, should reduce repeated last-value forecasts while retaining persistence for the one-week-ahead horizon.",
      "rationale": "The fixed short_lag case shows the needed dates and values are available: last_value 347 on 2024-11-09, target-prior 701 on 2023-11-25, and last-prior 462 on 2023-11-11, so a target-date-specific fallback can be checked without future rows.",
      "implementation_instructions": "Preserve the parent long-lag branch and the parent primary short-lag ratio when it is valid. For lag_days <= 28: filter history to dates <= issue_date, compute A_t as the nearest history value to target_end_date - 364 days within 7 days (retry 365 days if needed) and A_l as the nearest value to last_date - 364 days within 7 days; let L be the last finite nonnegative value. If A_l is finite positive and 0.5 <= A_t / A_l <= 2.0, use the parent forecast L * (1 + 0.5 * (A_t / A_l - 1)). Otherwise, if A_t is finite nonnegative, use the fallback forecast 0.5 * L + 0.5 * A_t; this covers zero denominators, missing A_l, and ratios outside the original bounds. If A_t is missing, use L. Clip to nonnegative and ensure finite. No fitted model is required, so runtime is negligible.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "short-lag primary ratio branch is active: A_t=701 and A_l=462 give ratio 1.517 within [0.5, 2], so prediction=347*(1+0.5*(701/462-1))=436.4 approx, not the fallback and not the raw last value 347."
      }
    }
  ]
}