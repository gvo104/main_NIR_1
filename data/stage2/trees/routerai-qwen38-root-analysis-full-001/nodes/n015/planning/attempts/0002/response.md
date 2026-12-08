{
  "directions": [
    {
      "title": "Ratio-scaled seasonal reference for short-lag",
      "hypothesis": "The ratio of the last observation to its 52-week-prior counterpart captures year-over-year season intensity. Scaling the target's seasonal reference by this ratio should reduce MAE on the 28 short-lag origins where the flu is in an active phase and pure persistence under- or over-predicts relative to the seasonal level.",
      "rationale": "In the short_lag case, the last observation (2516 on 2024-11-09) is approximately 91% of its seasonal counterpart (2776 on 2023-11-11), while the target's seasonal reference (4387 on 2023-11-25) is far above the persistence value of 2516, indicating the ratio approach captures the ongoing upward trajectory toward the seasonal peak.",
      "implementation_instructions": "Read history.csv and task.json. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: (1) Find seasonal_counterpart_date = last_obs_date - 364 days. Search history for observations within ±14 days of that date; if found, compute ratio = last_obs / mean(those observations). (2) Find target_seasonal_date = target_end_date - 364 days. Search history for observations within ±14 days of target_seasonal_date; if found, compute target_seasonal_ref = mean(those observations). (3) forecast = ratio * target_seasonal_ref. Fallback hierarchy: if no seasonal counterpart within ±14 days, widen to ±28 days; if still none, use persistence (last observation). If no target seasonal reference within ±28 days, use persistence. Ensure forecast is finite and nonnegative (clip to 0 if negative). If history is empty, output 0. For long-lag origins (lag_days > 28), retain the parent's smoothed seasonal reference logic unchanged (mean within ±14 days of 52-week-prior target date, with the same fallback hierarchy).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Forecast equals (2516/2776)*4387 ≈ 3997, which is greater than persistence (2516) and less than the raw seasonal reference (4387), confirming the ratio-scaled branch is taken."
      }
    },
    {
      "title": "Bounded log-linear trend for short-lag",
      "hypothesis": "During the flu rise or fall phase, a log-linear trend on recent observations captures momentum that pure persistence misses. Capping the extrapolation at the seasonal reference prevents the explosive over-prediction that caused ancestor n002 to fail (MAE 11319), yielding a bounded forecast that tracks momentum without diverging.",
      "rationale": "The short_lag recent observations (287, 261, 548, 1070, 1440, 2516) show strong exponential growth with a weekly log-slope of approximately 0.35, projecting to roughly 3500 next week. The seasonal reference (4387) provides a natural upper bound, so the bounded forecast stays in the plausible range [2516, 4387] rather than diverging as unbounded log-linear extrapolation does.",
      "implementation_instructions": "Read history.csv and task.json. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: (1) Take the last N = min(6, len(history)) observations. (2) Fit OLS: log(admissions) = a + b*t where t = 0, 1, ..., N-1. (3) Project: log_pred = a + b*N (one week ahead). pred = exp(log_pred). (4) Find target_seasonal_ref: observations within ±14 days of (target_end_date - 364 days); if none within ±28 days, set target_seasonal_ref = None. (5) If target_seasonal_ref is not None: upper_cap = max(target_seasonal_ref, last_obs * 2.0); lower_cap = min(target_seasonal_ref, last_obs * 0.5). Clamp pred to [lower_cap, upper_cap]. (6) If target_seasonal_ref is None: clamp pred to [last_obs * 0.5, last_obs * 2.0]. Fallback: if N < 3, use persistence. If b is NaN or non-finite, use persistence. For long-lag origins (lag_days > 28), retain the parent's smoothed seasonal reference logic unchanged. Ensure final forecast is finite and nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "The log-linear projection from the last 6 points yields a value strictly between 2516 (last obs) and 4387 (seasonal cap), confirming the bounded trend branch produces a momentum-adjusted forecast above persistence but below the seasonal reference."
      }
    }
  ]
}