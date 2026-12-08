{
  "directions": [
    {
      "title": "Single-point seasonal ratio for short-lag",
      "hypothesis": "The 2-week window averaging in the parent smooths away the rapid week-over-week signal during the rising flu phase, biasing the scale factor toward 1.0 when the true ratio is further from 1. Reverting to single-point last_val/rp restores the sharper signal and should recover MAE closer to n020's 4848 from the parent's 5655 across the 28 short-lag origins.",
      "rationale": "Ancestor n020 (single-point ratio) achieved MAE 4848 while the parent n042 (2-week window ratio) achieved 5655, a 16% degradation. The 28 short-lag origins dominate the score, and the window change is the only modification between n020 and n042.",
      "implementation_instructions": "In the short-lag branch (lag_days <= 28): replace cur_mean = window_mean(dates, values, last_date, window=2) with cur_val = last_val (the most recent observation). Replace ref_mean = window_mean(dates, values, ref_prior, window=2) with ref_val = nearest_value(dates, values, ref_prior, max_gap_days=14). Compute scale = clip(cur_val / ref_val, 0.25, 4.0) and pred = tp * scale. Fallback: if ref_val is None or ref_val <= 0, use pred = tp if tp is available, else last_val. The long-lag branch remains unchanged (pred = tp or last_val). Keep all existing input reading, filtering, clamping, and output logic identical.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"],
        "expected": "Short-lag branch executes: tp=2776 (nearest to 2023-11-23), cur_val=2516 (last obs 2024-11-09), ref_val=2776 (nearest to 2023-11-09). scale=clip(2516/2776,0.25,4.0)=0.906. pred=2776*0.906=2516.0."
      }
    },
    {
      "title": "Clipped seasonal-ratio long-lag forecast",
      "hypothesis": "For the 7 long-lag origins (161-203 day gap), the parent discards all current-level information and outputs the prior-year target value directly. Incorporating the current-to-prior-year level ratio, clipped to [0.6, 1.8], captures whether the current season is running above or below last year while bounding the extrapolation risk over a ~29-week horizon. Expected benefit on the 7 long-lag origins where the current level deviates from last year.",
      "rationale": "In the long_lag fixed input, last_val=2337 (2024-04-27) versus rp=909 (2023-04-29) indicates the current season is running ~2.6x last year's spring level. The parent outputs tp=3422 unchanged, ignoring this signal. A clipped ratio of 1.8 yields pred=6160, which better reflects the elevated season while avoiding the unbounded 2.6x extrapolation.",
      "implementation_instructions": "In the long-lag branch (lag_days > 28): compute target_prior = target_end_date - 364d and ref_prior = last_date - 364d. Get tp = nearest_value(dates, values, target_prior, 14) and rp = nearest_value(dates, values, ref_prior, 14). If tp is not None and rp is not None and rp > 0: ratio = clip(last_val / rp, 0.6, 1.8); pred = tp * ratio. Else: pred = tp if tp is not None else last_val. Keep the short-lag branch as the parent implements it (with 2-week window). Keep all input reading, filtering, clamping, and output logic unchanged.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Long-lag branch: tp=3422 (2023-11-18), rp=909 (2023-04-29), last_val=2337. ratio=clip(2337/909, 0.6, 1.8)=1.8. pred=3422*1.8=6159.6, which differs from parent's 3422."
      }
    }
  ]
}