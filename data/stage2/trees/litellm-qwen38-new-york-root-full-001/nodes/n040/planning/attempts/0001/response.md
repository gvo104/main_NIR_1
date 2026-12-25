{
  "directions": [
    {
      "title": "Single-week YoY ratio (revert window to 1)",
      "hypothesis": "The parent's 4-week equal-weight ratio dilutes the intensity signal during seasonal ramp-up, inflating MAE on the 28 fresh origins. Reverting to the single-week ratio (latest_val / its prior-year counterpart) restores n019's responsive mechanism and should recover ~102 MAE on fresh origins, bringing total MAE back toward 334.",
      "rationale": "n019 (single-week ratio) scored 334.04 while the parent (4-week ratio) scored 415.64. Since the stale-origin logic is identical in both, the entire 81.6 MAE regression comes from the 4-week averaging on fresh origins, where the season is rapidly changing and older weeks in the window have very different intensity.",
      "implementation_instructions": "1. Read task.json (target_end_date) and history.csv (date, admissions). Sort by date. 2. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0. 3. Find anchor: row closest to target_end_date - 364 days; accept if within 28 days, else anchor_val = None. 4. If lag_days > 28 (stale): prediction = anchor_val if available, else latest_val. 5. If lag_days <= 28 (fresh): find prior-year counterpart of latest observation (row closest to latest_date - 364 days, accept if within 28 days). If found and prior_val > 0: ratio = latest_val / prior_val, clip to [0.25, 4.0]. Else: ratio = 1.0. base = anchor_val if available else latest_val. prediction = base * ratio. 6. Clamp prediction to finite nonnegative. Fallback: if n == 0, prediction = 0. If no anchor and no prior counterpart, prediction = latest_val.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "lag_days=14 (fresh). ratio = 55/88 = 0.625. anchor = 178. prediction = 178 * 0.625 = 111.25."
      }
    },
    {
      "title": "Damped season-intensity ratio for stale origins",
      "hypothesis": "For the 7 stale origins (lag 161-203 days), the parent uses the unadjusted same-week-last-year anchor, implicitly assuming identical season intensity. When the current season is markedly stronger or weaker than last year (as in the long_lag case where April admissions are ~4x last year), the anchor under- or over-predicts. A damped ratio from the latest observation to its prior-year counterpart, applied to the anchor, captures the season-level shift while the 0.5 damping prevents over-committing to a single-week ratio from a different part of the season.",
      "rationale": "In the long_lag fixed input, the latest observation (2024-04-27, 163) is 4.4x its prior-year counterpart (2023-04-29, 37), indicating a much stronger current season. The unadjusted anchor (2023-11-18, 123) ignores this. A damped ratio of 1 + (4.41-1)*0.5 = 2.70 would adjust the anchor to ~332, reflecting the stronger season without fully trusting the extreme April ratio.",
      "implementation_instructions": "1. Read task.json and history.csv. Sort by date. 2. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0. 3. Find anchor: row closest to target_end_date - 364 days; accept if within 28 days, else anchor_val = None. 4. If lag_days <= 28 (fresh): use single-week ratio (same as Direction 1): find prior-year counterpart of latest obs within 28 days; if prior_val > 0, ratio = latest_val/prior_val clipped to [0.25, 4.0], else ratio = 1.0; prediction = (anchor_val or latest_val) * ratio. 5. If lag_days > 28 (stale): find prior-year counterpart of latest obs (row closest to latest_date - 364 days, within 28 days). If anchor_val is not None and prior_val > 0: raw_ratio = latest_val / prior_val; damped_ratio = 1 + (raw_ratio - 1) * 0.5; clip damped_ratio to [0.25, 4.0]; prediction = anchor_val * damped_ratio. Else: prediction = anchor_val if available, else latest_val. 6. Clamp to finite nonnegative. Fallback: if n == 0, prediction = 0. If no prior counterpart for stale origin, fall back to unadjusted anchor.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"],
        "expected": "lag_days=203 (stale). raw_ratio = 163/37 ≈ 4.41. damped_ratio = 1+(4.41-1)*0.5 ≈ 2.70. anchor = 123. prediction ≈ 123 * 2.70 ≈ 332."
      }
    }
  ]
}