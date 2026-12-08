{
  "directions": [
    {
      "title": "Seasonal ratio trajectory",
      "hypothesis": "Multiplying the last observation by the ratio of seasonal values at target-time vs last-observation-time captures the direction and acceleration of the flu season. For short-lag origins where flu is rising (ratio > 1), this yields a higher and more accurate prediction than the parent's linear 50/50 blend. Expected benefit: reduced MAE on the 28 short-lag origins where the seasonal trajectory is informative.",
      "rationale": "In the short_lag case, last_val=2516 (2024-11-09) while the seasonal values show 2023-11-11=2776 and 2023-11-25=4387, a ratio of ~1.58. The parent's linear blend gives 0.5*2516+0.5*4387=3452, but the multiplicative ratio gives 2516*1.58≈3975, which better reflects the accelerating flu season visible in the calendar rows.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write prediction 0. 3. Compute last_date, last_val from the final row. 4. Compute t52_target = target_end_date - 364 days; find nearest observation within 14 days → y52_target. 5. Compute t52_last = last_date - 364 days; find nearest observation within 14 days → y52_last. 6. Fallback: if y52_last < 100 or either seasonal point is unavailable, fall back to parent's blend (weight=14/(14+lag), pred=(1-w)*last_val+w*y52_target). 7. Otherwise compute ratio = y52_target / y52_last; pred = last_val * ratio. 8. Clamp pred to [0, 50000] to guard against extreme ratios. 9. Write prediction to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "prediction > 3000, since seasonal ratio 4387/2776≈1.58 applied to last_val 2516 yields ≈3975, reflecting the rising flu season"
      }
    },
    {
      "title": "Seasonal-dominant weight for long-lag",
      "hypothesis": "For long-lag origins (gap > 60 days), the last observation is from a different flu season (spring) while the 52-week seasonal point is from the same season (winter) as the target. The parent's weight 14/(14+lag)≈0.06 gives 94% weight to the irrelevant spring value. Raising the minimum seasonal weight to 0.5 when a valid seasonal point exists should substantially reduce MAE on the 7 long-lag origins.",
      "rationale": "In the long_lag case, last_val=2337 (2024-04-27, spring tail) while y52=3422 (2023-11-18, winter peak). The parent predicts 0.935*2337+0.065*3422≈2407, dominated by the stale spring value. A 50/50 blend gives 2880, and pure seasonal gives 3422—both closer to the expected winter flu level.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write prediction 0. 3. Compute last_date, last_val. 4. Compute t52 = target_end_date - 364 days; find nearest observation within 14 days → y52. If unavailable, set y52 = last_val. 5. Compute lag_days = (target_end_date - last_date).days, clamped to ≥0. 6. Compute base_weight = 14.0/(14.0 + lag_days). 7. If lag_days > 60 and y52 != last_val (i.e., a distinct seasonal point was found), set weight = max(base_weight, 0.5). Otherwise weight = base_weight. 8. pred = (1.0 - weight) * last_val + weight * y52. 9. Clamp to non-negative finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18"],
        "expected": "prediction > 2800, since the revised weight max(0.065, 0.5)=0.5 shifts the blend toward y52=3422, giving 0.5*2337+0.5*3422≈2880"
      }
    }
  ]
}