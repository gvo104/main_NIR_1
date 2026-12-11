{
  "directions": [
    {
      "title": "Hybrid persistence + seasonal naive by lag regime",
      "hypothesis": "Short-lag origins (14d) are well-served by persistence (n002 MAE 516 confirms), while long-lag origins (161-203d) benefit from the prior-year same-week value because the last observation is 4-5 months before the flu peak and carries little signal about November intensity. Expected effect: match or beat persistence on 28 short-lag origins and reduce error on 7 long-lag origins where persistence predicts ~150 but the true November value is likely 300-500.",
      "rationale": "The parent LightGBM model (MAE 647.68) underperforms the simple persistence baseline (MAE 516.03) by 131 points, indicating the model overfits on short-lag origins where it should approximate the last observation. The long_lag fixed input shows last observation 2024-04-27=151 (end of season) while the prior-year same-week 2023-11-18=360 (peak), a 2.4x gap that persistence cannot bridge.",
      "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 28: prediction = last observed admissions (persistence). 4. If lag_days > 28: find the row in history whose date is closest to (target_end_date - 364 days) within a 14-day window. If found, prediction = that row's admissions. 5. Fallback for long-lag if no prior-year match within 14 days: use the median of all available admissions. 6. Fallback if history has 0 rows: prediction = 0.0. 7. Clip prediction to max(0, prediction). 8. Write to ./working/prediction.json. No model fitting, no external packages beyond pandas/numpy. Runtime < 1 second per origin.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "lag_days=203>28 so seasonal-naive branch fires; nearest row to 2024-11-16 minus 364d=2023-11-18 is exactly 2023-11-18 (0d diff), prediction=360.0"
      }
    },
    {
      "title": "Hybrid persistence + clipped seasonal ratio for long lag",
      "hypothesis": "A bounded year-over-year intensity ratio applied to the prior-year same-week value captures inter-season strength differences that pure seasonal naive misses. The ratio is computed over the last 8 weeks where both current and prior-year data coexist, clipped to [0.5, 2.0] to prevent extreme extrapolation from end-of-season comparisons. Expected effect: modest improvement over pure seasonal naive on long-lag origins when the current season is measurably stronger or weaker than the prior year at comparable calendar positions.",
      "rationale": "The long_lag input shows current April median (~151) vs prior-year April (2023-04-29=26), a ratio of ~5.8 that is far outside a plausible transferable range to November peak. Clipping to [0.5, 2.0] bounds the adjustment while still allowing the model to signal a stronger season. The n015 ancestor (12-week median ratio, MAE 796.96) failed because it applied unbounded ratios to all origins including short-lag where the ratio is irrelevant.",
      "implementation_instructions": "1. Read task.json and history.csv as before. 2. If lag_days <= 28: prediction = last observed admissions. 3. If lag_days > 28: (a) Find prior-year target value: nearest row to (target_end_date - 364d) within 14 days. If not found, fallback to median of all admissions. (b) Compute ratio: for each of the last 8 rows in available history, find the nearest prior-year row (date - 364d) within 14 days. Collect all (current, prior) pairs where prior > 0. ratio = median(current/prior) over these pairs. (c) If fewer than 3 valid pairs or any prior value is 0, set ratio = 1.0. (d) Clip ratio to [0.5, 2.0]. (e) prediction = prior_year_target_value * clipped_ratio. 4. Fallback if no prior-year target: prediction = median of all admissions. 5. Clip to max(0, prediction). 6. Write to ./working/prediction.json. Runtime < 1 second.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-20"],
        "expected": "lag_days=203>28, seasonal-ratio branch. Prior-year target=360 (2023-11-18). Last 8 rows include 2024-04-27=151; its prior-year match 2023-04-29=26 gives pair ratio 151/26~5.8. With multiple such pairs the median ratio exceeds 2.0, so clipped_ratio=2.0, prediction=360*2.0=720.0"
      }
    }
  ]
}