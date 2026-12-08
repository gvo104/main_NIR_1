{
  "directions": [
    {
      "title": "Seasonal ratio scaling with flu-season guard",
      "hypothesis": "The year-over-year severity ratio at the last observation predicts the ratio at the target week when both fall in flu season (Oct–Mar). Multiplying the 52-week seasonal value by this ratio captures a level shift the parent's additive blend cannot. Expected to reduce MAE on the 28 short-lag origins where the last observation is in the same season as the target.",
      "rationale": "In the short_lag case, the last observation (2024-11-09, value 2516) and its 52-week counterpart (2023-11-11, value 2776) give a ratio of 0.906, indicating this year's flu is running ~9% below last year. The parent's additive blend (0.5×2516 + 0.5×4387 = 3451.5) does not exploit this multiplicative relationship; a ratio-scaled seasonal (4387 × 0.906 ≈ 3975) directly encodes the severity shift.",
      "implementation_instructions": "1. Read history.csv and task.json; parse target_end_date. 2. If history empty, write 0. 3. Compute target_52w = target_end_date - 364 days. Find nearest observation to target_52w (within 14 days); if found, set y52_target = its value, else y52_target = last_val. 4. Compute last_52w = last_date - 364 days. Find nearest observation to last_52w (within 14 days). 5. Season guard: check if both last_date.month and target_end_date.month are in {10,11,12,1,2,3}. If not, fall back to parent blend: weight = 14/(14+lag_days); pred = (1-weight)*last_val + weight*y52_target. 6. If season guard passes and last_52w observation found with value > 0: ratio = last_val / val_at_last_52w. Clamp ratio to [0.3, 3.0] to avoid extreme values. pred = y52_target * ratio. 7. If last_52w observation not found or its value is 0: fall back to parent blend. 8. Clamp pred to non-negative finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Season guard passes (Nov and Nov both in flu season). Ratio = 2516/2776 ≈ 0.906. Prediction = 4387 × 0.906 ≈ 3975, which differs from the parent's 3451.5 and is closer to the seasonal anchor adjusted for this year's milder level."
      }
    },
    {
      "title": "Exponential trend extrapolation blended with seasonal",
      "hypothesis": "During active flu ramp-up or decline, a short-window exponential trend captures momentum that the parent's single last-value persistence discards. Blending the trend extrapolation with the 52-week seasonal value should improve the 28 short-lag origins where recent values show consistent directionality, while the seasonal anchor prevents runaway extrapolation.",
      "rationale": "In the short_lag case, the last six values (287, 261, 548, 1070, 1440, 2516) show strong acceleration consistent with flu season onset. The parent uses only the last value (2516) as its persistence component, ignoring that the trajectory is steepening. A geometric-mean growth factor over the last 4 weeks gives a trend estimate (~3400) that better reflects the expected next-week level than the flat 2516, while blending with the seasonal (4387) keeps the forecast anchored.",
      "implementation_instructions": "1. Read history.csv and task.json; parse target_end_date. 2. If history empty, write 0. 3. Compute target_52w = target_end_date - 364 days. Find nearest observation within 14 days; if found set y52 = its value, else y52 = last_val. 4. Compute lag_days = (target_end_date - last_date).days, clamp to [0, ∞). 5. Trend estimation: take the last min(6, n) observations. If n < 4, set trend_val = last_val. Otherwise, compute the geometric mean of week-over-week ratios for the last 4 intervals: g = (v[-1]/v[-5])^(1/4) if v[-5] > 0, else g = 1.0. Clamp g to [0.5, 2.0]. trend_val = last_val * g. 6. Blend weight for seasonal: w = 14.0 / (14.0 + lag_days) (same as parent). pred = (1.0 - w) * trend_val + w * y52. 7. If trend_val is non-finite or negative, fall back to parent: pred = (1-w)*last_val + w*y52. 8. Clamp pred to non-negative finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Geometric growth over last 4 intervals: (2516/548)^(1/4) ≈ 1.70. trend_val = 2516 × 1.70 ≈ 4277. With w=0.5, pred = 0.5×4277 + 0.5×4387 ≈ 4332, versus parent's 3451.5. The trend component captures the ramp-up momentum the parent discards."
      }
    }
  ]
}