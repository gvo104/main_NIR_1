{
  "directions": [
    {
      "title": "Lag-gated persistence-seasonal forecast",
      "hypothesis": "Input availability creates two regimes. When the latest observation is within 28 days of target_end_date, the current weekly level is more predictive than a prior-year lookup; when the latest observation is far older, the same-week-last-year anchor is less stale than the latest observation. Gating on the computed lag should reduce the parent's fresh-origin errors while retaining seasonal behavior for stale origins.",
      "rationale": "The persistence ancestor had MAE 370.457, lower than the parent's 532.714, and the fixed long_lag case shows the latest row 2024-04-27=163 is 203 days from target while 2023-11-18=123 is the same-week-last-year anchor.",
      "implementation_instructions": "Read ./input/task.json for target_end_date and ./input/history.csv. Sort by date. If history is empty, prediction=0. Let latest_date be the maximum date and latest_val its admissions. Compute lag_days=(target_end_date-latest_date).days, treating negative values as 0. Compute anchor_date=target_end_date-364 days and choose the closest history row to anchor_date; if no row is within 28 days of anchor_date, anchor_val=None, otherwise anchor_val is that row's admissions. If lag_days <= 28, prediction=latest_val. If lag_days > 28, prediction=anchor_val if anchor_val is not None else latest_val. Clamp to a finite nonnegative number and write ./working/prediction.json with key prediction. Fallbacks: empty history=0; missing anchor uses latest_val; nonfinite admissions are treated as 0 and that row is ignored when choosing the closest row.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "Computed lag from 2024-04-27 to 2024-11-16 is 203 days, so the stale seasonal branch is taken and prediction is 123 from 2023-11-18, not 163."
      }
    },
    {
      "title": "YoY ratio-adjusted seasonal anchor",
      "hypothesis": "The pure same-week-last-year lookup discards the current season's level. For fresh origins, the ratio of the latest week to its own same-week-last-year equivalent estimates how much stronger or weaker the current year is, and scaling the target anchor by that ratio should reduce error when year-to-year intensity changes. For stale origins, the ratio is unreliable, so retain the unadjusted anchor.",
      "rationale": "In short_lag the parent would use 2023-11-25=178 for target 2024-11-23, while the latest week 2024-11-09=55 is only 62.5% of its prior-year counterpart 2023-11-11=88, indicating the prior-year anchor may be too high if current intensity persists.",
      "implementation_instructions": "Read ./input/task.json for target_end_date and ./input/history.csv. Sort by date. If history is empty, prediction=0. Compute latest_date, latest_val, and lag_days=(target_end_date-latest_date).days, treating negative values as 0. Find the closest history row to target_end_date-364 days; if none is within 28 days, anchor_val=None, otherwise anchor_val is its admissions. If lag_days > 28, prediction=anchor_val if anchor_val is not None else latest_val. If lag_days <= 28, find the closest row to latest_date-364 days; let denom be its admissions if present and finite, otherwise 0. If denom > 0, ratio=latest_val/denom clipped to [0.25, 4.0], base=anchor_val if anchor_val is not None else latest_val, and prediction=base*ratio. If denom <= 0 or missing, prediction=latest_val. Clamp to a finite nonnegative number and write ./working/prediction.json with key prediction. Fallbacks: missing anchor uses latest_val; zero or missing denominator uses latest_val; nonfinite admissions are treated as 0 and ignored for closest-row lookup.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "lag_days=14 <= 28; anchor=178 from 2023-11-25, latest=55 from 2024-11-09, denominator=88 from 2023-11-11, so prediction=178*55/88=111.25."
      }
    }
  ]
}