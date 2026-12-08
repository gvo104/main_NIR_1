{
  "directions": [
    {
      "title": "Smoothed level-adjusted seasonal naive",
      "hypothesis": "The parent's ratio y52_target/y52_last uses a single noisy observation in the denominator. Replacing it with a smoothed 4-week mean level ratio (recent 4-week mean / corresponding last-year 4-week mean) reduces variance in the scaling factor, especially when last year's values are low (denominator < 500) where a single noisy point can swing the ratio by 20-50%. Expected benefit: reduced MAE on short-lag origins where the seasonal transition creates low-denominator instability.",
      "rationale": "In the short_lag case, y52_last=2776 and y52_target=4387 give ratio 1.58. But in other short-lag origins, last year's value at the corresponding pre-season point can be very low (hundreds), making the single-point ratio highly volatile. The ancestor n019 (MAE 5510) outperforms the parent (MAE 5552) partly because its linear blend is less sensitive to a single noisy seasonal point.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write prediction 0. 3. Compute last_date, last_val from final row. 4. Compute t52_target = target_end_date - 364 days. Find the 4 observations nearest to t52_target (within ±21 days); take their mean as S_target. If fewer than 2 found, use single nearest within 14 days; if none, S_target = None. 5. Compute t52_last = last_date - 364 days. Find the 4 observations nearest to t52_last (within ±21 days); take their mean as S_last. If fewer than 2 found, use single nearest within 14 days; if none, S_last = None. 6. Compute lag_days = (target_end_date - last_date).days, clamped to [0, 400]. 7. If S_target is not None and S_last is not None and S_last >= 50: level_ratio = S_target / S_last; pred = last_val * level_ratio. 8. Else if S_target is not None: pred = S_target (plain seasonal naive). 9. Else: weight = 14.0/(14.0 + lag_days); pred = (1-weight)*last_val + weight*last_val. 10. Clamp pred to [0, 50000]. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "S_target uses 2023-11-25 (4387) and nearby weeks; S_last uses 2023-11-11 (2776) and nearby weeks. Since flu is rising (recent values 548→1070→1440→2516), level_ratio > 1, so prediction > 2516 (last_val). The smoothed ratio should be closer to 1 than the raw ratio 4387/2776=1.58 if surrounding weeks moderate it."
      }
    },
    {
      "title": "Trend-projected seasonal blend",
      "hypothesis": "The parent discards the slope of the recent trajectory, using only the last point scaled by a seasonal ratio. For short-lag origins (28/35), fitting a linear trend to the last 6 weeks and projecting to target_end_date captures acceleration/deceleration that a single-point ratio misses. Blending the trend projection with the 52-week seasonal naive at 50/50 for short lag, and falling back to seasonal-naive-dominant for long lag, should reduce MAE by exploiting the recent slope signal.",
      "rationale": "In the short_lag case, recent values are 287, 261, 548, 1070, 1440, 2516 showing strong acceleration. A linear trend over 6 weeks projects well above last_val=2516, while the seasonal ratio gives ~3976. The true target likely reflects continued acceleration. The parent's single-point ratio cannot distinguish between steady rise and accelerating rise; the trend can.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write prediction 0. 3. Compute last_date, last_val. 4. Take the last min(8, n) observations. Fit OLS linear regression: y = a + b*x where x is weeks from first of these points (x=0,1,2,...). 5. Compute x_target = (target_end_date - first_of_window_date).days / 7.0. trend_pred = a + b * x_target. Clamp trend_pred to [0, 50000]. 6. Compute t52_target = target_end_date - 364 days; find nearest observation within 14 days → y52_target. 7. Compute lag_days = (target_end_date - last_date).days, clamped to [0,400]. 8. If lag_days <= 30 and y52_target is not None: pred = 0.5 * trend_pred + 0.5 * y52_target. 9. Else if y52_target is not None: weight = 14.0/(14.0 + lag_days); pred = weight * y52_target + (1-weight) * last_val. 10. Else: pred = last_val. 11. Clamp pred to [0, 50000]. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "lag_days=203 > 30, so the long-lag branch is taken. y52_target=3422 (from 2023-11-18). weight=14/(14+203)=0.0645. pred = 0.0645*3422 + 0.9355*2337 ≈ 2408. Prediction is dominated by last_val=2337, close to but slightly above it, and well below y52_target=3422."
      }
    }
  ]
}