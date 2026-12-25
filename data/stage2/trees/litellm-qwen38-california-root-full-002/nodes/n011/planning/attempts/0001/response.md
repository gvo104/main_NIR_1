{
  "directions": [
    {
      "title": "52-week analogue primary for long-lag",
      "hypothesis": "The 52-week analogue (target_end_date minus 364 days) captures the specific seasonal week position more accurately than a broad month-window median. For the 7 long-lag origins, using the closest row to the analogue date as the primary estimate should reduce MAE by ~18 points relative to the parent, matching n004's performance on those origins.",
      "rationale": "n004 (52-week analogue chain for long-lag) scored MAE 516.03 while the parent (multi-year seasonal median for long-lag) scored 534.66. The 18.6-point difference is entirely attributable to the 7 long-lag origins since both use identical persistence for the 28 short-lag origins.",
      "implementation_instructions": "For gap > 14 days: (1) Compute analogue_date = target_end_date - 364 days. (2) Find the row in history whose date is closest to analogue_date. If the absolute distance is <= 21 days, use that row's admissions value as the forecast. (3) If no row is within 21 days, fall back to the parent's multi-year seasonal median: collect rows whose month is in {target_month-1, target_month, target_month+1} (mod 12); if >= 2 rows, use their median. (4) If fewer than 2 seasonal rows, use overall median of all admissions. (5) If history is empty, output 0. Short-lag branch (gap <= 14) remains unchanged: use the last observation's admissions value. All values must be nonnegative and finite.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-03-23"],
        "expected": "Analogue date is 2024-11-16 minus 364 days = 2023-11-18. The calendar row 2023-11-18 has admissions=360 and distance=0 days, so the forecast should be exactly 360.0."
      }
    },
    {
      "title": "Weighted 3-week average for short-lag",
      "hypothesis": "A weighted average of the last 3 observations (weights 0.5, 0.3, 0.2 from most recent) reduces single-week reporting noise while preserving responsiveness to recent trends. For the 28 short-lag origins, this should lower MAE relative to pure last-observation persistence by smoothing out week-to-week volatility.",
      "rationale": "The short_lag case shows high week-to-week volatility in recent values (30, 30, 70, 130, 89, 142), indicating that any single week is a noisy estimate of the underlying level. A short weighted average reduces variance without introducing significant lag bias given the 7-day spacing.",
      "implementation_instructions": "For gap <= 14 days: (1) Take the last 3 rows from history (sorted by date ascending). (2) If exactly 3 or more rows exist, compute forecast = 0.5 * last + 0.3 * second_last + 0.2 * third_last. (3) If exactly 2 rows exist, compute forecast = 0.6 * last + 0.4 * second_last. (4) If exactly 1 row exists, use that row's value (pure persistence). (5) If history is empty, output 0. Long-lag branch (gap > 14) remains unchanged from parent: multi-year seasonal median with 52-week analogue fallback chain. All values must be nonnegative and finite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Last 3 values are 142 (Nov 9), 89 (Nov 2), 130 (Oct 26). Weighted forecast = 0.5*142 + 0.3*89 + 0.2*130 = 71 + 26.7 + 26 = 123.7. Expected prediction is 123.7, which differs from the parent's 142.0."
      }
    }
  ]
}