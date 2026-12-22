{
  "directions": [
    {
      "title": "Restore short-lag persistence",
      "hypothesis": "For 14-day gaps, the most recent released week is the strongest level signal. Replacing the parent's two-week average with the last observation should restore responsiveness on the 28 short-lag origins and lower MAE, especially when adjacent weeks differ as in the short_lag case (15 then 55).",
      "rationale": "n001, which used the last observation for gap <= 28, had MAE 349.74, while parent n013 uses the mean of the last two values and has MAE 436.59. The fixed short_lag recent rows show 2024-11-02=15 and 2024-11-09=55, so the parent's average dilutes the latest level.",
      "implementation_instructions": "Modify only the gap_days <= 28 branch in the parent. Read ./input/task.json for target_end_date and ./input/history.csv, sort by date. Compute gap_days from the last row to target_end_date. If gap_days <= 28, set prediction = float(admissions.iloc[-1]) instead of the mean of the last two values. Fallback: if history is empty, prediction = 0.0; if one row exists, the same last-value rule applies. Leave the parent's gap_days > 28 branch unchanged so this direction is independently implementable. Clamp to max(0.0, prediction) and write prediction.json. No division is used, so no zero-denominator fallback is needed.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09"],
        "expected": "gap from 2024-11-09 to 2024-11-23 is 14 <= 28, so the short branch is taken and the output is the last row value, 55.0."
      }
    },
    {
      "title": "Same-week-last-year anchor for long-lag",
      "hypothesis": "For gaps > 28 days, the latest observation can be many months old and may represent a different seasonal phase. Using the same week last year as the sole level signal should reduce long-lag error and overall MAE relative to the parent's geometric blend, particularly when the stale current value is far from the target season.",
      "rationale": "n005 introduced the geometric blend for long lag and its MAE was 356.90, above n001's 349.74. The fixed long_lag case has last observation 2024-04-27=163 and target-364 week 2023-11-18=123, showing the current value can pull the forecast away from the same-season anchor.",
      "implementation_instructions": "Modify only the gap_days > 28 branch in the parent. Read ./input/task.json for target_end_date and ./input/history.csv, sort by date. Compute gap_days. If gap_days > 28, set target_last_year = target_end_date - pd.Timedelta(days=364), find the row whose date is closest to target_last_year, and set prediction to that row's admissions. If multiple dates tie, take the earliest. Fallback: if history is empty, prediction = 0.0; if no seasonal row can be found but a last row exists, use the last admissions. Do not use last_val, sqrt, or max in the long branch. Keep the parent's short branch unchanged for this independent direction. Clamp to nonnegative and write prediction.json. No denominator is used, so no zero-denominator fallback is needed.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18"],
        "expected": "gap from 2024-04-27 to 2024-11-16 is 203 > 28, so the long branch selects 2023-11-18 as closest to target-364 and outputs 123.0, not sqrt(163*123)."
      }
    }
  ]
}