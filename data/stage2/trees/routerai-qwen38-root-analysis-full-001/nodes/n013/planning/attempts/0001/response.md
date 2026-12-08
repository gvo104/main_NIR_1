{
  "directions": [
    {
      "title": "Remove season-intensity ratio scaling",
      "hypothesis": "The ratio computed from the last 12 observations is noisy and introduces more error than it corrects for inter-seasonal intensity variation. Removing it and using the unscaled annual analogue for long-lag origins should reduce MAE by approximately 772 points (from 7126 toward 6354).",
      "rationale": "n005 (unscaled annual analogue for long-lag, MAE 6353.98) outperformed n013 (ratio-scaled, MAE 7125.92) by 771.94 MAE, indicating the ratio scaling is net harmful across the 7 long-lag origins.",
      "implementation_instructions": "In the long-lag branch (target_lag_days > 14 and n_rows >= 55), remove all ratio computation logic. Simply find the annual analogue A (closest observation to target_end_date minus 364 days) and set prediction = A. Keep the existing fallbacks: n_rows < 4 returns last value; 4 <= n_rows < 55 with long lag returns median of all admissions. The short-lag branch remains unchanged (linear trend extrapolation). Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback: if no observation exists within 7 days of target_end_date minus 364 days, use the overall median of admissions as A.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-03-23", "2024-03-30", "2024-04-06"],
        "expected": "Prediction equals 3422, the annual analogue value at 2023-11-18 (target_end_date 2024-11-16 minus 364 days), with no ratio multiplier applied."
      }
    },
    {
      "title": "Replace linear trend with persistence for short-lag",
      "hypothesis": "For a 14-day-ahead forecast, the most recent weekly observation is a more stable predictor than a linear trend fitted to 4-6 noisy points. Persistence should reduce MAE by approximately 20 points on the 28 short-lag origins.",
      "rationale": "n000 (persistence for all origins, MAE 6332.71) outperformed n005 (linear trend for short-lag, MAE 6353.98) by 21.27 MAE, implying linear trend extrapolation adds noise relative to the last observed value at 2-week lead.",
      "implementation_instructions": "In the short-lag branch (target_lag_days <= 14 and n_rows >= 4), replace the polyfit-based linear trend extrapolation with persistence: set prediction = float(df['admissions'].iloc[-1]). Remove the n_window, polyfit, and slope-sign logic entirely. Keep the existing fallback for n_rows < 4 (last value). The long-lag branch remains as the parent's logic (or as modified by direction 1 if combined). Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback: if n_rows == 0 (empty history), output 0.0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Prediction equals 2516, the last observed admissions value on 2024-11-09, with no trend extrapolation applied."
      }
    }
  ]
}