{
  "directions": [
    {
      "title": "Short-lag persistence with EW fallback",
      "hypothesis": "When the latest released observation is 14 days before target_end_date, the last admission count is the strongest one-week signal. Using it instead of the parent's 12-week half-life-4 EW average should reduce MAE on the 28 one-week origins while preserving parent behavior on long-gap origins.",
      "rationale": "Ancestor n000 persistence has MAE 6332.71, much lower than selected parent n009 MAE 13439.07, and validation origins include 28 cases with target_lag_days=14; the parent's exponential window dilutes the latest observation.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and keep only rows with date <= issue_date and date < target_end_date. If no rows remain, create ./working if needed and write prediction 0.0. Let last_date be the maximum date and y_last its admissions. Compute gap_days=(target_end_date-last_date).days. If gap_days <= 21, set forecast=y_last. Otherwise reproduce the parent EW: take the last min(12,n) rows, assign i=0 to the most recent row and i=1,2,... backward, weights=0.5**(i/4.0), forecast=sum(weights*values)/sum(weights); the denominator is positive whenever n>0. Clip forecast to max(0,forecast), replace nonfinite with 0.0, and write prediction.json with key 'prediction' and value float(forecast). Deterministic O(n).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "gap_days=14, so the short-lag branch activates and prediction equals the last released value 2516."
      }
    },
    {
      "title": "Long-gap previous-year same-week analogue",
      "hypothesis": "When the latest released observation is more than 28 days before target_end_date, the current level is from a different season; the same Saturday 364 days earlier carries the target's seasonal state and is expected to reduce MAE on the 7 long-lag origins.",
      "rationale": "Fixed long_lag has last observation 2024-04-27=2337, target 2024-11-16, gap 203 days, and a released prior same-week row 2023-11-18=3422; the parent discards this target-calendar signal and weights late-spring values.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and keep rows with date <= issue_date and date < target_end_date. If no rows remain, write 0.0. Let last_date and y_last be the latest row. Compute gap_days=(target_end_date-last_date).days. If gap_days <= 28, forecast=y_last. Else set candidate=target_end_date minus 364 days, which preserves Saturday alignment. If candidate is present in the filtered history, forecast that row's admissions. If not, search for the nearest row to candidate within 7 days, preferring smaller absolute day difference and earlier date; use that value if found. If no seasonal row is found, fallback to y_last. Clip to max(0,forecast), replace nonfinite with 0.0, and write prediction.json with key 'prediction' and value float(forecast). No averaging denominator is used; empty-history fallback returns 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "gap_days=203, so the long-gap branch activates; target_end_date minus 364 days is 2023-11-18 and its released value is 3422, so prediction equals 3422."
      }
    }
  ]
}