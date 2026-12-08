{
  "directions": [
    {
      "title": "Raw same-season reference for long-lead (no ratio)",
      "hypothesis": "The spring-to-spring ratio (last_val / ylead) does not transfer to fall/winter levels; removing it for long-lead origins eliminates a systematic upward bias and should reduce MAE on the 7 long-lead origins where the parent currently over-predicts.",
      "rationale": "The parent's overall MAE (6638.43) is worse than n018 (6349.60) which used persistence for long-lead. The only change is the long-lead branch, which applies a ratio computed from April values to a November target. In the long_lag case, scale = 2337/909 = 2.57 clipped to 2.0, inflating the prediction from 3422 to 6844.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 28 (short-lead): keep the parent's ratio-adjusted seasonal naive unchanged (t52 = target_end_date - 364d, find nearest within 14d as y52; l52 = last_date - 364d, find nearest within 14d as ylead; if both exist and ylead > 0, scale = clip(last_val/ylead, 0.5, 2.0), pred = y52 * scale; else pred = last_val). 4. If lag_days > 28 (long-lead): t52 = target_end_date - 364d; find nearest observation to t52 within 21 days as y52. If found, pred = y52 (NO ratio adjustment). If not found, pred = last_val (persistence fallback). 5. Clamp to max(0, pred). Write to ./working/prediction.json. Fallback: if history is empty, write 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "Long-lead branch taken (lag_days=203>28). Prediction equals 3422 (the value at 2023-11-18, the same-season reference), not 6844 as the parent would produce with ratio clipping."
      }
    },
    {
      "title": "Multi-week seasonal average for both branches",
      "hypothesis": "A single week's observation is noisy; averaging all observations within a ±14-day window around the same-season date reduces variance and should improve MAE across all 35 origins by smoothing out week-to-week fluctuations in the seasonal reference.",
      "rationale": "In the short_lag case, the two calendar rows near t52=2023-11-25 are 2023-11-25 (4387) and 2023-11-11 (2776). A single-point reference picks one of these arbitrarily based on nearest-date, but their mean (3581.5) is more representative of the seasonal level and less sensitive to which specific week is selected.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. Compute lag_days = (target_end_date - last_date).days. 3. For both branches, compute t52 = target_end_date - 364d. 4. Find ALL observations within ±14 days of t52 (window = [t52 - 14d, t52 + 14d]). Let this set be S. 5. If S is non-empty: y52 = mean(values in S). Then compute l52 = last_date - 364d, find all observations within ±14 days of l52, let set be L. If L is non-empty and mean(L) > 0: scale = clip(last_val / mean(L), 0.5, 2.0); pred = y52 * scale. Else: pred = y52. 6. If S is empty: pred = last_val (persistence fallback). 7. Clamp to max(0, pred). Write to ./working/prediction.json. Fallback: if history is empty, write 0.0. The window width is the same (14 days) for both short and long lead to keep the logic uniform.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2023-11-11"],
        "expected": "Short-lead branch taken (lag_days=14<=28). The seasonal reference y52 is the mean of observations in [2023-11-11, 2023-12-09], which includes 4387 and 2776, giving y52=3581.5. Prediction is 3581.5 multiplied by the clipped ratio, not a single point value."
      }
    }
  ]
}