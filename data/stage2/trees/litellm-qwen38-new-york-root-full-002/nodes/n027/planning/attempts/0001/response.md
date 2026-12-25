{
  "directions": [
    {
      "title": "Scaled seasonal analogue for long-lag",
      "hypothesis": "The centered median slightly increased MAE vs the single-point analogue (336.06 vs 335.43), suggesting the median dilutes the signal. Scaling the single 364-day anchor by the ratio of the last observation to its own 364-day analogue captures relative seasonal intensity. When this year's season is stronger than last year's at the same calendar point, the November target should be proportionally higher. Expected to reduce long-lag error by 10-30% on the 7 long-lag origins.",
      "rationale": "n012 (single-point 364-day analogue, MAE 335.43) outperformed n027 (centered median, MAE 336.06), indicating the median window adds noise rather than reducing it. The long_lag case shows last obs 2024-04-27=163 vs its 364-day analogue 2023-04-29=37, a 4.4x ratio, suggesting this year's season is substantially stronger and the unscaled anchor of 123 underestimates the November target.",
      "implementation_instructions": "Read task.json for target_end_date and history.csv. Compute lag_days = (target_end_date - last_date).days. If lag_days <= 60, use the parent's short-lag formula (last + 0.5*max(0, last-prev)). If lag_days > 60: (1) anchor = target_end_date - 364 days; find the single nearest row to anchor within 28 days (use its value as base). (2) Compute scale: find the 364-day analogue of the last observation (last_date - 364 days, nearest row within 28 days). If found and its value > 0, ratio = last_val / analogue_val, clipped to [0.5, 2.0]. Otherwise ratio = 1.0. (3) forecast = base * ratio. Fallbacks: if no row within 28 days of anchor, expand to 42 days; if still none, use median of all admissions in the target month of the previous year; if none, median of all admissions; if empty, 0.0. Clamp to nonnegative finite.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "lag_days=203>60 so long-lag branch; anchor=2023-11-18 value=123; last obs 2024-04-27=163, its 364d analogue 2023-04-29=37, ratio=163/37=4.4 clipped to 2.0; forecast=123*2.0=246.0"
      }
    },
    {
      "title": "Blended short-lag with seasonal context",
      "hypothesis": "The parent's short-lag formula uses only the last two weeks and discards seasonal context. During flu season onset (values rising from near-zero), the 364-day analogue provides a stronger signal for the target level than the recent trend alone. Blending 60% damped trend with 40% seasonal analogue should reduce MAE on the 28 short-lag origins by capturing where the season was heading last year at this point.",
      "rationale": "In the short_lag case, recent values are 7,0,5,7,15,55 (clear seasonal onset) and the 364-day analogue at 2023-11-25 is 178. The parent's damped trend gives 75, which may underpredict if the season follows last year's trajectory. The seasonal context is entirely discarded by the parent's short-lag branch.",
      "implementation_instructions": "Read task.json and history.csv. Compute lag_days. If lag_days <= 60: (1) damped = last + 0.5*max(0, last-prev) (or just last if only 1 row). (2) seasonal_anchor = target_end_date - 364 days; find nearest row within 14 days of seasonal_anchor. If found, seasonal = that row's value. If not found within 14 days, expand to 28 days. If still not found, seasonal = None. (3) If seasonal is not None and seasonal > 0: forecast = 0.6*damped + 0.4*seasonal. Otherwise forecast = damped. If lag_days > 60: use the parent's centered median logic unchanged (anchor = target_end_date - 364, median within 21 days, fallbacks as in parent). Fallback for empty history: 0.0. Clamp to nonnegative finite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "lag_days=14<=60 so short-lag branch; damped=55+0.5*(55-15)=75; seasonal_anchor=2023-11-26, nearest row 2023-11-25=178; forecast=0.6*75+0.4*178=116.2"
      }
    }
  ]
}