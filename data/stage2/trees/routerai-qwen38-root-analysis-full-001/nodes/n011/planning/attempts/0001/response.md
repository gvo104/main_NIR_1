{
  "directions": [
    {
      "title": "Short-lag seasonal-bridge ratio",
      "hypothesis": "For the 28 origins with target_lag_days <= 14, the latest observation and the 14-day year-over-year change at the same calendar dates are more informative than persistence alone. Scaling the last observation by (target analogue / last-observed analogue) uses the available seasonal slope and is expected to reduce MAE when influenza is ascending or descending over the two-week gap.",
      "rationale": "In short_lag, 2024-11-09=2516, while the same two-week window last year is 2023-11-11=2776 to 2023-11-25=4387, a large seasonal change that the parent's persistence branch discards.",
      "implementation_instructions": "Modify only the target_lag_days <= 14 branch of the parent. Read task.json and history.csv; parse dates; sort by date; keep rows with date <= issue_date. If 0 rows output 0.0; if 1 row output that value. Let last be the final row, base=last.admissions, lag=(target_end_date-last.date).days. For lag <= 14, find the nearest row to target_end_date - 364 days (A) and to last.date - 364 days (B), accepting a match within 7 days. If both exist: if B > 0, r = A / B clipped to [0.5, 2.0] and pred = base * r; otherwise pred = A if A > 0 else base. If only A exists, pred = A if A > 0 else base. If no analogue exists, pred = base. Keep the long-lag branch unchanged, ensure finite nonnegative, and write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "lag=14, so it takes the short-lag seasonal-bridge branch and outputs 2516 * (4387 / 2776) approximately 3976.1, not the persistence value 2516."
      }
    },
    {
      "title": "Long-lag full-season intensity ratio",
      "hypothesis": "For the seven origins with target_lag_days > 14, the parent scales the target's annual analogue with ratios from only the last four observations, which in long_lag are late-spring values. A median year-over-year ratio over the season beginning at the target's annual analogue uses all released same-season observations and is expected to reduce MAE by capturing full-season intensity rather than a short terminal tail.",
      "rationale": "long_lag has 83 rows ending 2024-04-27, includes target analogue 2023-11-18=3422, and includes 2024-03-23=5911 outside the parent's last-4 window, so a full-season ratio pool is available.",
      "implementation_instructions": "Replace only the long-lag branch. Read task.json and history.csv; parse dates; sort; keep rows with date <= issue_date. Keep 0/1 row fallbacks. For lag > 14 and n_rows >= 55: find the nearest row to target_end_date - 364 days; let A_date and A be its date and value. If A is found, season_rows = rows with A_date <= date <= min(last_date, A_date + 210 days). For each season row y, find the nearest row x to y.date - 364 days within 7 days; if x.admissions > 0, append y.admissions / x.admissions. If at least 3 ratios exist, R = median(ratios), clip R to [0.5, 2.0], and pred = A * R. If fewer than 3 ratios exist or A is missing, pred = A if A exists and A > 0, else median of the last 52 values if available, else median of all values. For n_rows < 55, use A if found and >0, else median of all values. Skip zero denominators. Ensure finite nonnegative and write prediction.json. Do not change the short-lag branch.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "lag=203>14, so it uses the long-lag full-season branch with A=2023-11-18 (3422); the season window starts at 2023-11-18 rather than only the last four rows and includes 2024-04-27=2337 vs 2023-04-29=909, so output is 3422*clip(median_ratio,0.5,2.0) or 3422 if fewer than 3 valid ratios."
      }
    }
  ]
}