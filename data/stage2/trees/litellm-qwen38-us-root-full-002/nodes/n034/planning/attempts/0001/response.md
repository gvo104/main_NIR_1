{
  "directions": [
    {
      "title": "Damped seasonal EWES for short lags",
      "hypothesis": "For the 28 lag-14 origins, the last several weeks encode current-season acceleration discarded by the parent's single YoY ratio. A damped Holt-Winters seasonal forecast from the last up to 104 weekly rows should reduce MAE when growth differs from last year's single-week change; long-lag origins use a multi-season same-week base to avoid repeating the parent's single-year analogue.",
      "rationale": "short_lag recent_rows show admissions rising from 1070 on 2024-10-26 to 1440 on 2024-11-02 and 2516 on 2024-11-09, while the parent uses only 2516/2776 and the 2023-11-25 analogue, discarding the multi-week trajectory.",
      "implementation_instructions": "Read task.json and history.csv, sort by date, and use only published rows. Let last_date be the final row, lag_days=(target_end_date-last_date).days, and h=max(1, round(lag_days/7)). If lag_days<=28 and len(df)>=104, fit damped additive-trend Holt-Winters on the last up to 104 rows with period 52 and damping 0.9. Try multiplicative seasonality only if all fit values are >0 to avoid zero-denominator issues; otherwise use additive seasonality. Initialize level to the mean of the first 52 values, trend to 0, and seasonal factors to 1 or 0. The only features are past admissions and weekly time index, so training matches the released history and target calendar. Deterministically choose alpha, beta, and gamma from {0.3,0.6,0.8} x {0.02,0.05,0.1} x {0.05,0.15,0.3} by minimum one-step-ahead MAE over the last 26 fit rows after warm-up; ties use the smallest values. Forecast h and take the h-th value. If lag_days>28, len(df)<104, or the fit fails or is nonfinite, use a multi-season base: for k=1,2,3 find exact or +/-7 day values at target_end_date-364*k; if none, use median of the last 52 rows, else 0; if one candidate, use it; if multiple, use normalized recency weights 0.75^(k-1). Clamp to finite nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "lag_days=14 and history_rows=111, so the short-lag EWES branch is selected; h=2 from 2024-11-09=2516 to 2024-11-23, and the fit includes the rising values 1070, 1440, and 2516."
      }
    },
    {
      "title": "Recency-weighted multi-season seasonal base",
      "hypothesis": "For the seven lag-161+ origins, the latest observation is months before target, so the relevant signal is previous seasons at the same calendar week. A recency-weighted average of up to three prior same-week candidates should reduce single-season variance; for short lags, applying the latest single YoY ratio to this multi-season base retains current-scale information without the n016 multi-ratio average.",
      "rationale": "long_lag has target_end_date 2024-11-16, last recent row 2024-04-27=2337 (lag 203), and visible k=1 candidate 2023-11-18=3422; with history_rows=83 ending at 2024-04-27, the full file spans about 83 weeks back, so an earlier same-week candidate may be present but is discarded by the parent.",
      "implementation_instructions": "Read task.json and history.csv, sort by date, and use only published rows. Let last_date be the final row and lag_days=(target_end_date-last_date).days. Build a multi-season base: for k=1,2,3, set candidate_date=target_end_date-364*k and find the exact row or nearest row within +/-7 days. Keep finite nonnegative values. If none, base=median(last 52 admissions), or 0 if none. If one candidate, base=that value. If two or more, use recency weights w=0.75^(k-1), normalize over found candidates, and base=sum(w*value)/sum(w). If lag_days<=28, also compute prior_value near last_date-364 within +/-7 days; if prior_value is finite and >0, ratio=last_value/prior_value and prediction=base*ratio; otherwise prediction=base. If lag_days>28, prediction=base. Clamp to finite nonnegative. This preserves the interface and uses only prior-year rows for the seasonal base; zero or missing prior_value triggers the no-ratio fallback.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "lag_days=203>28, so the long-lag branch is taken; 2023-11-18=3422 is accepted as the k=1 candidate, and the prediction is the recency-weighted average of found prior-year candidates, falling back to 3422 if no earlier candidate is found."
      }
    }
  ]
}