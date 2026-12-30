{
  "directions": [
    {
      "title": "Damped Seasonal Ratio for Short Lag",
      "hypothesis": "The full year-over-year ratio over-corrects on the 28 short-lag origins, inflating MAE relative to the persistence baseline (275.23 vs 281.26). Blending 50% with persistence reduces the variance of the ratio estimate, particularly when the denominator (analogue_at_last) is small or the ratio is extreme, yielding lower MAE on origins where the seasonal shape deviates from last year.",
      "rationale": "The persistence baseline (n000, MAE 275.23) outperforms the parent (n017, MAE 281.26) by ~6 points over 35 origins. Since 28 of 35 origins are short-lag and the parent applies the full seasonal ratio there, the ratio is net-harmful on those origins. A damped version retains the seasonal signal while reducing over-correction.",
      "implementation_instructions": "For target_lag_days <= 30: (1) Compute analogue_at_target = admissions closest to (target_end_date - 365d). (2) Compute analogue_at_last = admissions closest to (last_date - 365d). (3) If analogue_at_last > 5: ratio = analogue_at_target / analogue_at_last; prediction = last_obs * (1 + 0.5 * (ratio - 1)). This is a 50% convex blend between persistence (last_obs) and full seasonal ratio (last_obs * ratio). (4) If analogue_at_last <= 5: prediction = analogue_at_target (same fallback as parent). For target_lag_days > 30: keep the parent's long-lag logic unchanged (peak-to-peak calibrated analogue). Clamp to max(0, prediction); if not finite, set to 0.0. Required inputs: history.csv, task.json. No additional packages needed beyond pandas and numpy.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "last_obs=34, analogue_at_target=102 (2023-11-25), analogue_at_last=54 (2023-11-11), ratio=1.889. Damped prediction = 34*(1+0.5*0.889) = 49.1, which lies strictly between persistence (34) and full ratio (64.2)."
      }
    },
    {
      "title": "Mean-Based Season Calibration for Long Lag",
      "hypothesis": "Peak-to-peak calibration is sensitive to a single extreme week in either season window. Replacing the peak ratio with the mean-of-season ratio provides a more stable calibration factor, reducing error on the 7 long-lag origins where a single anomalous peak week could distort the scaling by 20-40%.",
      "rationale": "The parent's long-lag mechanism uses current_peak/last_year_peak as a single scalar. In the long_lag fixed input, the current season includes values up to 216 (2024-03-23) while the last-year season's peak is unknown but likely lower. A mean-based ratio smooths over weekly noise and is less affected by one outlier week, giving a more representative severity comparison.",
      "implementation_instructions": "For target_lag_days > 30: (1) Define current_season window: [Oct 1 of (last_date.year - 1), last_date]. (2) Define last_year_season window: same window shifted back 365 days. (3) Filter history rows into each window. (4) If both windows have >= 1 row: mean_current = mean(admissions in current window); mean_last = mean(admissions in last-year window); if mean_last > 5: calibration = mean_current / mean_last; else calibration = 1.0. (5) If either window is empty: calibration = 1.0. (6) analogue_at_target = admissions closest to (target_end_date - 365d). (7) prediction = analogue_at_target * calibration. For target_lag_days <= 30: keep the parent's short-lag logic unchanged. Clamp to max(0, prediction); if not finite, set to 0.0. Required inputs: history.csv, task.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "last_date=2024-04-27, current season window 2023-10-01 to 2024-04-27, last-year window 2022-10-01 to 2023-04-27. analogue_at_target=72 (2023-11-18). Prediction = 72 * (mean_current / mean_lastyear), which differs from parent's 72 * (peak_current / peak_lastyear) and should be closer to 72 since means are less extreme than peaks."
      }
    }
  ]
}