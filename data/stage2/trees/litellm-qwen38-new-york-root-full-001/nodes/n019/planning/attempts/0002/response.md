{
  "directions": [
    {
      "title": "Multi-week ratio-adjusted seasonal anchor",
      "hypothesis": "Averaging the ratio over the last 4 weeks (and their prior-year counterparts) reduces variance in the ratio estimate. When the latest single week is noisy relative to its prior-year counterpart, the multi-week ratio gives a more stable intensity adjustment, lowering MAE on the 28 fresh origins.",
      "rationale": "The parent computes ratio = latest_val / (latest_val's prior-year counterpart) from a single week. In the short_lag case, the latest week is 55 vs prior-year 88, giving ratio 0.625. A single-week ratio is sensitive to weekly noise; averaging over 4 weeks smooths this. The 4 recent weeks (5, 7, 15, 55) average to 20.5, and their prior-year counterparts (including 2023-11-11=88) give a different average denominator, yielding a more robust ratio.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute lag_days = (target_end_date - latest_date).days. 3. If lag_days > 28 (stale): use parent logic (anchor or latest_val). 4. If lag_days <= 28 (fresh): (a) Find anchor: closest row to target_end_date - 364 days within 28 days. (b) Compute multi-week ratio: for each of the last min(4, n) weeks, find its closest prior-year counterpart (date - 364 days) within 28 days. Collect pairs (current_val, prior_val) where prior_val > 0. (c) If at least 2 valid pairs: ratio = sum(current_vals) / sum(prior_vals), clipped to [0.25, 4.0]. (d) If fewer than 2 valid pairs: fall back to single-week ratio (parent behavior). If no valid pair at all: prediction = latest_val. (e) prediction = (anchor_val or latest_val) * ratio. 5. Clamp to finite nonnegative. Fallback: if history has fewer than 4 rows, use min(4, n) weeks. If denominator sum is 0, fall back to latest_val.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2024-11-02"],
        "expected": "The multi-week ratio uses the average of last 4 weeks (5,7,15,55) divided by the average of their prior-year counterparts (including 2023-11-11=88). This ratio will differ from the parent's single-week ratio of 55/88=0.625, producing a prediction different from 111.25."
      }
    },
    {
      "title": "Center-weighted local seasonal anchor",
      "hypothesis": "A weighted average of up to 5 weeks centered on target_end_date minus 364 days (weights 1,2,3,2,1) captures the local seasonal shape more robustly than a single-week lookup. This reduces anchor noise when the target week's prior-year value is atypical relative to neighboring weeks, improving MAE on fresh origins.",
      "rationale": "In the short_lag case, the parent's anchor is the single value at 2023-11-25 = 178. The neighboring week 2023-11-18 = 123 (from long_lag calendar rows, same history) and 2023-11-11 = 88 (from short_lag calendar rows) show a rising trend into the anchor week. A center-weighted average of available neighbors (e.g., 88, 123, 178, and possibly 2023-12-02) gives a different anchor than 178 alone, better representing the local seasonal level.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute target_last_year = target_end_date - 364 days. 3. Find all history rows within 28 days of target_last_year. 4. If no rows within 28 days: anchor_val = None (fall back to latest_val as in parent). 5. If rows exist: sort by date, select up to 5 rows centered on target_last_year (closest to target_last_year gets highest weight). Assign weights [1,2,3,2,1] to the 5 rows (or proportionally if fewer). anchor_val = weighted average of their admissions. 6. Compute lag_days = (target_end_date - latest_date).days. 7. If lag_days > 28 (stale): prediction = anchor_val (or latest_val if None). 8. If lag_days <= 28 (fresh): compute ratio as in parent (latest_val / its prior-year counterpart, clipped [0.25,4.0]). If denominator <= 0 or missing: prediction = anchor_val (or latest_val). Otherwise: prediction = anchor_val * ratio. 9. Clamp to finite nonnegative. Fallback: if fewer than 2 rows within 28 days of target_last_year, use the single closest row (parent behavior).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2023-11-11"],
        "expected": "The weighted anchor uses 2023-11-25=178 (center) and 2023-11-11=88 (neighbor within 28 days) with center-weighting, producing an anchor value different from the parent's single-week anchor of 178. The final prediction = weighted_anchor * ratio, which differs from the parent's 178 * 0.625 = 111.25."
      }
    }
  ]
}