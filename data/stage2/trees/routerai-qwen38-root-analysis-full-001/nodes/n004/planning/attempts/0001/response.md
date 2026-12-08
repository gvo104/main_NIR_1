{
  "directions": [
    {
      "title": "Trend-extrapolated short-lag forecast",
      "hypothesis": "During seasonal transitions (ramp-up or decline), pure persistence is biased because it ignores the recent slope. A linear extrapolation of the last 4 observations to target_end_date captures momentum and should reduce MAE on the 28 short-lag origins where the trend is consistent. Expected benefit: 30-80 MAE reduction on short-lag origins with strong trends.",
      "rationale": "The short_lag case shows recent values 287, 261, 548, 1070, 1440, 2516 with a clear accelerating upward trend. Persistence gives 2516, but the linear slope over the last 4 points is approximately (2516-548)/3 ≈ 656/week, so 2 weeks ahead the extrapolation gives ~3828, which is closer to the annual analogue (4387) and likely closer to the true November peak value.",
      "implementation_instructions": "Read history.csv and task.json. Compute target_lag_days = (target_end_date - last_observed_date).days. If target_lag_days <= 14 (short-lag): take the last 4 observations (or all if fewer). Fit a simple linear regression of admissions vs. week_index (0,1,2,3) using numpy.polyfit. Extrapolate to the week index corresponding to target_end_date (i.e., index = 3 + target_lag_days/7). If the predicted value is negative, clip to 0. If the absolute slope is less than 50 admissions/week (weak trend), fall back to persistence (last value). If fewer than 3 rows, use persistence. If target_lag_days > 14 (long-lag): use the same annual analogue logic as the parent (value closest to target_end_date - 364 days, fallback to median if < 55 rows). Fallback for zero rows: predict 0.0. Fallback for one row: predict that value. Ensure output is finite and nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Forecast exceeds 2516 (persistence) because the linear slope over the last 4 points is strongly positive (~656/week), yielding a value in the range 3500-4500."
      }
    },
    {
      "title": "Seasonal-ratio adjusted annual analogue for long-lag",
      "hypothesis": "The raw annual analogue assumes the current season has the same intensity as last year. By computing the ratio of recent observations to their own annual analogues (measuring current-season intensity relative to last year), we can scale the target's annual analogue to reflect whether this season is running above or below last year's level. Expected benefit: 50-200 MAE reduction on the 7 long-lag origins when seasonal intensity differs year-over-year.",
      "rationale": "In the long_lag case, the last observation is 2024-04-27 (2337) and the annual analogue for the target is 2023-11-18 (3422). The recent spring values (5911, 5445, 4951, 3957, 2860, 2337) are from a post-peak decline. If we can find their corresponding 2023 spring analogues in the history, the ratio tells us whether 2024 is running hotter or cooler than 2023, allowing us to adjust the November forecast accordingly.",
      "implementation_instructions": "Read history.csv and task.json. Compute target_lag_days. If target_lag_days > 14 (long-lag): (1) Find the target's annual analogue: the row in history closest to target_end_date - 364 days. Call its value A. (2) For each of the last 4 observations, find its own annual analogue (row closest to obs_date - 364 days) in the history. If found, compute ratio_i = obs_value / analogue_value. (3) Compute the median ratio R from the available ratios. (4) If at least 2 ratios are available and R is between 0.5 and 2.0, the forecast is A * R. Otherwise, fall back to A (the raw annual analogue). (5) If fewer than 55 total rows, fall back to median of all observations. If target_lag_days <= 14: use persistence (last observed value), same as parent. Fallback for zero rows: 0.0. One row: that value. Ensure output is finite and nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-03-23", "2024-04-13", "2024-04-27"],
        "expected": "The annual analogue for target 2024-11-16 is 2023-11-18 (3422). The forecast equals 3422 * R where R is the median ratio of recent spring values to their 2023 spring analogues; if fewer than 2 valid ratios exist, forecast equals 3422 exactly."
      }
    }
  ]
}