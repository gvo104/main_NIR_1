{
  "directions": [
    {
      "title": "Short-Lag Log-Linear Persistence Blend",
      "hypothesis": "For 14-day short-lag origins, weekly influenza admissions often change geometrically rather than linearly. A log-linear extrapolation of the last six positive weeks, blended 50% with the last observed value, should reduce underforecasting during accelerating weeks and avoid repeated raw trend outputs by anchoring to the current level.",
      "rationale": "The short_lag case shows a multiplicative rise from 261 on 2024-10-12 to 548 on 2024-10-19, 1070 on 2024-10-26, 1440 on 2024-11-02, and 2516 on 2024-11-09; the parent linear trend discards this ratio structure, while the ancestor persistence baseline's lower MAE supports shrinkage toward the latest observation.",
      "implementation_instructions": "Keep the parent long-lag branch unchanged. For gap_days <= 28, take the last min(6,n) rows. If n >= 3 and all admissions in this window are > 0, fit OLS to log(admissions) versus t=(date - first_window_date).days/7 and set trend=exp(a+b*t_target), where t_target=(target_end_date-first_window_date).days/7. If S_tt == 0, the trend is nonfinite, or any window value is <= 0, fall back to the parent linear OLS trend on the last min(8,n) rows; if that is nonfinite, fall back to the last value. prediction=0.5*last_value+0.5*trend, clamp to 0. Handle n=0 as 0 and n=1 as the only value. Do not use rows after issue_date.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-12",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "gap_days=14 selects the short-lag branch; the log-linear trend on the last six positive rows exceeds 2516, so the 50/50 blend is finite, nonnegative, and strictly greater than 2516."
      }
    },
    {
      "title": "Long-Lag Additive Seasonal Bridge",
      "hypothesis": "For >28-day origins, the parent multiplicative ratio can be clipped to the same upper bound and produce repeated overforecasts when the current spring checkpoint is much larger than last year. A damped additive transfer of the prior-year absolute change from the last-observed checkpoint to the target date should preserve target-date seasonality while using the current level and reducing repeated clipped multipliers.",
      "rationale": "In long_lag, last 2024-04-27=2337, prior-year checkpoint 2023-04-29=909, and prior-year target analogue 2023-11-18=3422; the parent ratio 2337/909 exceeds its 2.0 clip, so an additive bridge gives a different case-specific forecast instead of the clipped ratio.",
      "implementation_instructions": "Keep the parent short-lag branch unchanged. For gap_days > 28, compute A as the median of up to 3 history rows closest to target_end_date-364 days; if fewer than 3 rows exist, use the median of all available rows, and if no rows are available set A=last_value. Compute B as the single row closest to last_obs_date-364 days. If A and B are finite and B > 0, prediction=last_value + 0.5*(A-B); if B == 0, prediction=0.5*last_value+0.5*A; if A is nonfinite, prediction=last_value. Clamp to 0. For n=0 use 0 and for n=1 use the only value. No future rows are used.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap_days=203 selects the long-lag branch; B is 2023-04-29 (909) and last is 2337, so prediction = 2337 + 0.5*(A-909), where A is the median of the three closest weeks to 2023-11-16 and includes 2023-11-18 (3422)."
      }
    }
  ]
}