{
  "directions": [
    {
      "title": "Short-lag positive-slope persistence",
      "hypothesis": "For 14-day-lag origins, a positive recent weekly slope indicates a one-week upward move; adding 50% of the last two-week slope to the latest observation should reduce underprediction during upturns, while nonpositive slope falls back to flat persistence.",
      "rationale": "In short_lag, recent rows 2024-10-26=63, 2024-11-02=95, 2024-11-09=182 show a strong one-week rise, which the parent's last-observation persistence discards.",
      "implementation_instructions": "Read task.json and history.csv, sort by date, keep rows with date <= issue_date. Let d0/v0 be the latest finite row. If none, write 0. If (target_end_date - d0).days <= 21: take the latest 3 finite rows; if at least 3 and (d0 - d_minus2).days > 0, slope=(v0 - v_minus2)/((d0 - d_minus2).days/7); else if at least 2 and (d0 - d_minus1).days > 0, slope=(v0 - v_minus1)/((d0 - d_minus1).days/7); else slope=0. If slope > 0, prediction=max(0, v0+0.5*slope), else prediction=v0. If lag > 21, prediction=v0. If denominators are zero, values are nonfinite, or fewer than two rows are available, use persistence when v0 exists and 0 otherwise. Write finite nonnegative prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "lag=14; last-three values 63,95,182 give positive slope, trend branch predicts 182+0.5*((182-63)/2)=211.75."
      }
    },
    {
      "title": "Long-lag downward-capped seasonal ratio",
      "hypothesis": "When the latest observation is more than 21 days before target, prior-year ratios between target-period level and the stale observation's calendar period show when target is seasonally lower than spring; applying only ratios below 1 to the latest value should reduce early-fall overprediction and keep persistence when ratio is >=1.",
      "rationale": "In long_lag, latest 2024-04-27=150, prior spring 2023-04-29=110, and prior target 2023-11-18=373, so an uncapped seasonal anchor would rise far above the stale level, while the capped ratio returns to 150.",
      "implementation_instructions": "Read task.json and history.csv, sort by date, keep rows with date <= issue_date. Let d0/v0 be the latest finite row. If none, write 0. If (target_end_date - d0).days <= 21, prediction=v0. If lag > 21: for offset in 1,2,3, set t=target_end_date-pd.DateOffset(years=offset) and s=d0-pd.DateOffset(years=offset). Find the nearest finite row to t within 14 days and the nearest finite row to s within 14 days. If both exist and the spring value is >0, add ratio=target_value/spring_value; skip zero or negative denominators. If ratios exist, r=median(ratios); if r < 1, prediction=max(0, v0*r), else prediction=v0. If no ratios exist, prediction=v0. If no v0 exists, prediction=0. Write finite nonnegative prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "lag=203; nearest prior-year ratio is 373/110 > 1, so the cap branch uses persistence and prediction=150."
      }
    }
  ]
}