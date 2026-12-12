{
  "directions": [
    {
      "title": "Median point-wise seasonal ratio for long-lag",
      "hypothesis": "Peak-to-peak ratio is a noisy single-point estimator of inter-season intensity change. Using the median of all point-wise ratios at matching calendar positions between current and prior seasons provides a more robust scaling factor, reducing variance in the long-lag prediction. Expected effect: lower MAE on the 7 long-lag origins where peak noise or asymmetric seasonal shapes distort the peak ratio.",
      "rationale": "The parent's long-lag method increased overall MAE from 479.84 (n007) to 500.19, implying the peak-ratio scaling hurt the 7 long-lag origins by ~102 MAE each. The long_lag case shows 2023-04-29=26 vs 2024-04-27=151, a 6x point-wise ratio, while the peak ratio may be very different—indicating the peak is not representative of the overall seasonal intensity shift.",
      "implementation_instructions": "Keep the short-lag branch (lag_days <= 28) identical to the parent. For the long-lag branch (lag_days > 28):\n1. Determine baseline as before (10th percentile, or 50 if n<20).\n2. Identify current season: contiguous block from the end where values > baseline. Record its dates and values.\n3. Identify prior season: scan backward past off-season values to find the next contiguous block where values > baseline. Record its dates and values.\n4. For each date in the current season, find the nearest prior-season observation within 7 days (by calendar date). If found, compute ratio_i = current_value_i / prior_value_i (only if prior_value_i > 0).\n5. If at least 3 valid ratios exist: median_ratio = median of all valid ratios, clamped to [0.3, 3.0].\n6. Find prior-year target-week value: nearest observation to target_end_date - 364 days within 7 days.\n7. If prior-year value found and median_ratio computed: prediction = prior_year_value * median_ratio.\n8. Fallback if prior-year value not found: prediction = median(current_season_values) * median_ratio.\n9. Fallback if fewer than 3 valid ratios: prediction = prior_year_value (no scaling).\n10. Fallback if no prior-year value and no valid ratios: prediction = median(all_values).\n11. Clamp to [0, inf]. Ensure finite.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2023-04-29"],
        "expected": "Point-wise ratio at April position is 151/26 ≈ 5.8 (clamped to 3.0). With other matching positions likely also >1, median_ratio will be clamped at 3.0. Prediction = 360 * 3.0 = 1080, which exceeds the prior-year value of 360, confirming the branch takes the scaled path with clamping active."
      }
    },
    {
      "title": "Unscaled prior-year value for long-lag",
      "hypothesis": "The peak-ratio scaling introduces more error than it removes for long-lag origins. Flu season intensity at a specific calendar week (November) is more predictable from the prior year's same-week value than from a peak-scaled adjustment, because the shape of the season (peak-to-tail ratio) varies independently of overall intensity. Expected effect: removing the ratio scaling reduces MAE on the 7 long-lag origins by eliminating a noisy multiplier.",
      "rationale": "n007 (MAE 479.84) outperformed n017 (MAE 500.19) by 20.35 MAE overall. Since 28 origins are short-lag (unchanged), the 7 long-lag origins degraded by ~102 MAE each when the peak-ratio scaling was added. This is direct evidence that the scaling mechanism is net-negative for long-lag predictions.",
      "implementation_instructions": "Keep the short-lag branch (lag_days <= 28) identical to the parent. For the long-lag branch (lag_days > 28):\n1. Compute prior_year_target = target_end_date - 364 days.\n2. Find the nearest observation in history to prior_year_target within 7 days.\n3. If found: prediction = that observation's admissions value.\n4. Fallback if no observation within 7 days: prediction = median of all admissions values in history.\n5. Fallback if n == 0: prediction = 0.0.\n6. Clamp to [0, inf]. Ensure finite.\nNo season identification, peak detection, or ratio computation is needed for the long-lag branch.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"],
        "expected": "Prior-year target is 2024-11-16 minus 364 days = 2023-11-18. Calendar row confirms 2023-11-18 exists with value 360. The method takes the branch 'prior-year value found' and outputs prediction = 360.0, with no ratio scaling applied."
      }
    }
  ]
}