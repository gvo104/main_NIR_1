{
  "directions": [
    {
      "title": "Previous-year same-week anchor for stale targets",
      "hypothesis": "When target_end_date is far beyond the last released week, the last observation is in the wrong season and can be repeated across stale origins. Forecasting from the nearest previous-year observation in the same week should reduce error on the 161-203-day lag origins while short-lag origins keep persistence.",
      "rationale": "long_lag has last 2024-04-27=151 but target 2024-11-16; available 2023-11-18=360 is the prior-year target week, information the parent discards.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates. Let last_date=max(date), last_val=admissions at last_date, lead=(target_end_date-last_date).days. If lead<=28, prediction=last_val. Else form anchors target_end_date-364d and target_end_date-371d. For each anchor, find the released row minimizing abs(date-anchor); among the two anchors choose the row with smaller gap, tie by later date. Accept if gap<=14, else accept nearest within 28, else fallback. If accepted, prediction=that row's admissions; otherwise prediction=last_val. If history empty or unreadable, prediction=0. Coerce to float, replace NaN with 0, and max(value,0).",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "lead 203 > 28; nearest prior-year target anchor is 2023-11-18, so prediction is 360 rather than last value 151."
      }
    },
    {
      "title": "Same-season year-over-year ratio for current targets",
      "hypothesis": "For 14-day lag origins, target and latest observation share seasonal phase, so last year's seasonal ratio between target week and latest week applied to the current level captures week-over-week epidemic motion. It should lower short-lag MAE when the season is rising or falling and make forecasts depend on target_end_date.",
      "rationale": "short_lag supplies 2023-11-25=459 near target 2024-11-23 and 2023-11-11=231 near the prior-year counterpart of 2024-11-09=142; the parent discards this ratio and outputs 142.",
      "implementation_instructions": "Read task/history. Let last_date=max(date), last_val=admissions at last_date, lead=(target_end_date-last_date).days. If lead>28, use stale fallback: nearest released row to target_end_date-364d/-371d within 28d using the same tie rule, else last_val. If lead<=28, form target anchors target_end_date-364d/-371d and latest anchors last_date-364d/-371d. Find nearest released rows y_target and y_last by minimum date gap, tie by later date. If y_target and y_last exist and y_last>0, ratio=clamp(y_target/y_last, 0.0, 4.0) and prediction=last_val*ratio. If denominator zero or a required row is missing, prediction=last_val. If history empty, prediction=0. Coerce to finite nonnegative float.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2023-11-25",
          "2023-11-11",
          "2024-11-09"
        ],
        "expected": "lead 14; y_target=459 (2023-11-25), y_last=231 (2023-11-11), ratio=459/231, prediction=142*(459/231) approximately 282, not 142."
      }
    }
  ]
}