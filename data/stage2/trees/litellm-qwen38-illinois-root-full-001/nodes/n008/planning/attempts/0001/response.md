{
  "directions": [
    {
      "title": "Lag-gated 52-week seasonal ratio",
      "hypothesis": "The parent's seasonal ratio is useful when the last observation is recent but can be hazardous when the latest observation is many weeks old because the 52-week-before-last-obs denominator is from a different seasonal phase. Gating the ratio to short gaps and using the unscaled prior-year target-week value for long gaps should reduce large errors on the 161-203 day origins while preserving the parent's short-lag mechanism.",
      "rationale": "In the supplied long_lag case, the last observation is 2024-04-27 with 86 admissions, the target is 2024-11-16, the prior-year target-week value at 2023-11-18 is 72, and the prior-year last-observation counterpart at 2023-04-29 is 19. The parent would compute 72 * 86 / 19 = 325.26, whereas the two calendar anchors are 72 and 86.",
      "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date, and ./input/history.csv for date,admissions. Sort by date and keep only date <= issue_date. If empty, write prediction 0. Let d_last/y_last be the last row. Compute gap_days = (target_end_date - d_last).days. Define find_value(target, tol_days=3) to return the exact or nearest admission within 3 days, else None. Compute y_target_prior = find_value(target_end_date - 364 days) and y_last_prior = find_value(d_last - 364 days). If gap_days <= 28: if y_target_prior is not None, then if y_last_prior is not None and y_last_prior > 0 set prediction = y_target_prior * y_last / y_last_prior, otherwise set prediction = y_target_prior; else set prediction = y_last. If gap_days > 28: if y_target_prior is not None set prediction = y_target_prior, otherwise set prediction = y_last. Fallbacks: missing seasonal counterpart uses the other available estimate; zero or missing y_last_prior disables the ratio; empty history or nonfinite negative result becomes 0. Write one finite nonnegative number to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap_days = 203, which is greater than 28, so the method takes the long-gap branch and outputs the prior-year target-week value 72 from 2023-11-18, not 72*86/19 = 325.26."
      }
    },
    {
      "title": "Short-lag linear momentum with seasonal fallback",
      "hypothesis": "For the 28 origins with a 14-day gap, the parent discards the recent week-to-week slope. A short linear trend fitted to the last up to three weekly observations and projected to target_end_date can capture early-season acceleration, while stale origins fall back to the prior-year same-week value as a stable seasonal anchor.",
      "rationale": "The supplied short_lag recent rows show 2024-10-26=12, 2024-11-02=27, and 2024-11-09=34, a positive weekly slope, and target_end_date 2024-11-23 is exactly two weeks after the last observation, so a calendar-aligned trend forecast is directly supported by released inputs.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv, keep date <= issue_date, and sort. Let d_last be the last observation date and target = target_end_date. Compute gap_days = (target - d_last).days and x_target = gap_days / 7. If gap_days <= 28: select the last up to 3 rows; if fewer than 2 rows, the date span is zero, or the OLS denominator sum((x - xbar)^2) is zero, go to fallback. Otherwise set x_i = (date_i - d_last).days / 7 and fit an ordinary least squares line y_i = a + b*x_i using only these historical points. The fitted features are past weekly admissions and past calendar dates only; x_target uses task.json and no future observations. Set prediction = a + b*x_target. If prediction is nonfinite or negative, go to fallback. Fallback and long-gap branch: compute y_target_prior = find_value(target - 364 days, tol_days=3); if y_target_prior is not None set prediction = y_target_prior, otherwise set prediction to the last observed value, or 0 if no history. Clamp to nonnegative finite. Write ./working/prediction.json with one number.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "gap_days = 14 <= 28, so the OLS branch uses x=-2,-1,0 with y=12,27,34; the fitted line has slope 11 per week and intercept 35.333, and x_target=2 gives prediction 57.33."
      }
    }
  ]
}