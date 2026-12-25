{
  "directions": [
    {
      "title": "Short-lag seasonal-persistence blend",
      "hypothesis": "For the 28 short-lag origins, the target week is only 14 days after the last observation, so the current level is useful, but the parent's 8-week linear trend discards the prior-year same-season value available at the target date. Forecast short lags as 0.5 * last observation + 0.5 * nearest prior-year row within 14 days of target_end_date - 364 days. This anchors the one-week-ahead forecast to the actual calendar season and avoids extrapolating noisy recent slope; expected to reduce MAE when the recent trend is volatile or the season is turning. Long lags keep the parent multi-year seasonal average.",
      "rationale": "short_lag provides target_end_date 2024-11-23, last observation 2024-11-09=142, and calendar row 2023-11-25=459, a prior-year seasonal anchor unused by the parent's linear trend.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse and sort dates. Let last_observed_date be the maximum date and target_lag_days=(target_end_date-last_observed_date).days. If target_lag_days <= 28: recent=admissions on last_observed_date. Set anchor=target_end_date-pd.Timedelta(days=364). Among history rows with abs(date-anchor)<=14 choose the row with smallest absolute difference; ties choose the earliest date. If none, use abs(date-anchor)<=28; if still none, seasonal=recent. prediction=0.5*recent+0.5*seasonal. If target_lag_days > 28: keep the parent multi-year seasonal average: for k=1..9 collect rows within 14 days of target_end_date-pd.Timedelta(days=364*k), stop when anchor+14 days < first date, and mean them; if none, use overall mean. Fallbacks: if history is empty write 0; if prediction is nonfinite or negative, replace with recent for short or overall mean for long; clip to 0. No division is used, so no zero-denominator case. Write finite nonnegative JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "target_lag_days=14 selects the short branch; nearest prior-year to 2024-11-23-364d is 2023-11-25=459, so prediction=0.5*142+0.5*459=300.5."
      }
    },
    {
      "title": "Persistence short, trend-free harmonic long",
      "hypothesis": "The aggregate path shows the linear-trend parent is worse than earlier lag-adaptive variants, and the released long case has a stale last observation but a strong prior-year seasonal anchor. Use persistence for target_lag_days <=28 and a trend-free harmonic annual model for target_lag_days >28. The harmonic fit uses only past calendar phase, so it can forecast stale targets without unbounded trend extrapolation; expected to reduce long-lag MAE while the short branch avoids slope overfitting.",
      "rationale": "long_lag has target_end_date 2024-11-16, stale last row 2024-04-27=151, and calendar row 2023-11-18=360, a 364-day-prior seasonal anchor for the target.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse and sort dates. Let last_observed_date be the maximum date and target_lag_days=(target_end_date-last_observed_date).days. If target_lag_days <= 28: prediction=last observed admissions (persistence); if no history, prediction=0. If target_lag_days > 28: let d=(date-first_observed_date).days for all history rows and target_d=(target_end_date-first_observed_date).days. Fit admissions to intercept, sin(2*pi*d/364), and cos(2*pi*d/364) using np.linalg.lstsq. These features are known from past dates and the target calendar date only, so no future observations are used. prediction=intercept+sin/cos terms at target_d. If n<8, the fit is unavailable or nonfinite, or prediction<0, fall back to the parent long multi-year seasonal average: mean rows within 14 days of target_end_date-364*k for k=1..9, else overall mean. Fallbacks: if history is empty write 0; if prediction is nonfinite after fallback use overall mean or 0; clip to 0. No division is used, so no zero-denominator case. Deterministic and below the time limit.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "target_lag_days=203 >28 selects the long branch; 2024-11-16 is 364 days after 2023-11-18, so the 364-day harmonic phase matches the 2023-11-18=360 anchor, and output is finite nonnegative."
      }
    }
  ]
}