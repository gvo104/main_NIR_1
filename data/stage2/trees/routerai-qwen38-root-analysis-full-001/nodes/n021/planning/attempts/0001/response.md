{
  "directions": [
    {
      "title": "Damped momentum for short-lag origins",
      "hypothesis": "For 14-day lag origins (28 of 35), a damped one-step trend pred = last + 0.5*(last - prev) captures the direction of seasonal change that pure persistence ignores. During rapid rises (autumn build-up) it reduces under-prediction; during declines it reduces over-prediction. Expected MAE improvement concentrated on the 28 short-lag origins.",
      "rationale": "The short_lag fixed input shows admissions rising from 287 to 2516 over the last 6 weeks, indicating strong positive momentum. The parent's persistence rule predicts exactly 2516, ignoring that the weekly increment is accelerating (~+1076 in the last step). A damped trend would predict higher, closer to the likely true value during a rapid seasonal build-up.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter to date <= min(issue_date, target_end_date), finite admissions, sort by date. 2. If n == 0, write 0.0. 3. Compute lag_days = (target_end_date - last_date).days. 4. If lag_days <= 120: if n >= 2, set pred = last_val + 0.5 * (last_val - prev_val) where prev_val is the second-to-last observation; if n == 1, set pred = last_val. 5. If lag_days > 120: use the parent's seasonal-naive logic (nearest observation to target_end_date - 364d within 14-day window; fallback to last_val). 6. Clamp pred to max(0, pred). Ensure finite. Write round(pred, 2) to ./working/prediction.json. Fallback: if any step produces NaN or negative, use last_val clamped to 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "With last=2516 and prev=1440, pred = 2516 + 0.5*(2516-1440) = 3054.0. Branch: prediction > 2516 (strictly greater than the parent's persistence output)."
      }
    },
    {
      "title": "Blended seasonal-persistence for long-lag origins",
      "hypothesis": "For long-lag origins (7 of 35, gaps 161-203 days), blending the prior-year seasonal anchor with the last observation at 50/50 hedges between year-over-year level shifts and seasonal shape. The last observation carries information about the current season's magnitude that a pure prior-year lookup discards. Expected reduction in absolute error on the 7 long-lag origins when the current season's level differs from last year's.",
      "rationale": "The long_lag fixed input shows the last observation (2024-04-27, value 2337) is from spring while the target is mid-November. The prior-year anchor (2023-11-18, value 3422) captures the seasonal level but ignores that the 2023-24 season may have a different overall magnitude than 2022-23. The parent uses only 3422, discarding the 2337 signal entirely.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter to date <= min(issue_date, target_end_date), finite admissions, sort by date. 2. If n == 0, write 0.0. 3. Compute lag_days = (target_end_date - last_date).days. 4. If lag_days <= 120: use persistence (pred = last_val), same as parent. 5. If lag_days > 120: compute target_52w_ago = target_end_date - 364 days. Find the observation nearest to target_52w_ago within 14 days (same nearest_value logic as parent). If found, set seasonal_anchor to that value and pred = 0.5 * seasonal_anchor + 0.5 * last_val. If not found, set pred = last_val (fallback). 6. Clamp pred to max(0, pred). Ensure finite. Write round(pred, 2) to ./working/prediction.json. Fallback: if seasonal_anchor or last_val is non-finite, use 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "seasonal_anchor = 3422 (from 2023-11-18, exact match to target_52w_ago), last_val = 2337. pred = 0.5*3422 + 0.5*2337 = 2879.5. Branch: prediction < 3422 (strictly less than the parent's pure seasonal output) and > 2337."
      }
    }
  ]
}