{
  "directions": [
    {
      "title": "Robust short-lag seasonal ratio",
      "hypothesis": "For the 28 origins with a 14-day lag, the parent's mean ratio of the last four weeks to their prior-year equivalents can be distorted by isolated high or zero weeks. A clipped median ratio, shrunk toward 1, preserves the useful season-to-season level shift but lowers variance, expected to reduce short-lag MAE when weekly admissions are noisy.",
      "rationale": "short_lag recent rows show 2024-10-05=2, 2024-11-02=95, and 2024-11-09=182, so the mean current level is sensitive to one large week, which the parent uses directly.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date, keep rows with date <= issue_date. If n=0, write 0. Compute S as the observation closest to target_end_date - 365 days if within 14 days; tie-break earlier date; if none, S=median of the last min(12,n) values. If (target_end_date - last_date).days <= 42, take the last min(4,n) rows. For each row (d,v), find the closest observation to d - 365 days within 14 days; if found with prior value p > 0, add r = v/p. If at least 2 valid r values exist, set r0=median(r), R=1+0.6*(r0-1), clip R to [0.25,4], and prediction=S*R; otherwise prediction=S. If lag > 42, prediction=S. Clamp the final value to finite and nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-02",
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "target_lag_days=14 takes short-lag branch; S=534 from 2023-11-25; last-4 window includes 2024-11-02=95 and 2024-11-09=182; output is finite nonnegative, with fallback to 534 if fewer than 2 valid ratios."
      }
    },
    {
      "title": "Long-lag season-scale seasonal forecast",
      "hypothesis": "For the 7 origins with 161-203-day lags, the parent uses only the prior-year target and discards the latest available spring level. Scaling the prior-year target by a clipped median ratio from the last 12 available weeks to their prior-year equivalents captures a persistent season-intensity shift, expected to reduce long-lag MAE when the latest season is running above or below the prior year.",
      "rationale": "long_lag has 2024-04-27=150 and calendar row 2023-04-29=110, a comparable spring observation that the parent's plain seasonal naive for target 2024-11-16 ignores.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort, keep date <= issue_date. If n=0, write 0. Compute S as the observation closest to target_end_date - 365 days if within 14 days; tie-break earlier date; if none, S=median of the last min(12,n) values. If lag_days <= 42, keep the parent short-lag logic: last min(4,n) rows, mean current / mean matched prior-year values where p>0; if at least 2 pairs and R in [0.1,10], prediction=S*R, else S. If lag_days > 42, take the last min(12,n) rows; for each (d,v), find closest d - 365 within 14 days; if p>0 add r=v/p. If at least 4 valid r values exist, R=median(r), clip R to [0.25,4], prediction=S*R; otherwise prediction=S. Clamp finite nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "target_lag_days=203 takes long-lag branch; S=373 from 2023-11-18; the 12-week scale window includes 2024-04-27=150 matched to 2023-04-29=110; output is finite nonnegative and equals 373 if fewer than 4 valid ratios."
      }
    }
  ]
}