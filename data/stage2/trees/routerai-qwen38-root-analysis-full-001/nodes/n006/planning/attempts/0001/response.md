{
  "directions": [
    {
      "title": "Lag-aware hybrid: persistence for short-lag, seasonal naive for long-lag",
      "hypothesis": "For origins where the last observation is within 28 days of target_end_date (28 of 35 origins), persistence captures the current level and momentum far better than a 52-week-prior value. For origins where the last observation is 161+ days prior (7 of 35 origins), the last value is from a different flu season and the 52-week-prior value anchors to the correct seasonal level. Switching on lag should yield MAE below both pure persistence (6332.71) and pure seasonal naive (9213.83).",
      "rationale": "The persistence baseline (n000) achieved MAE 6332.71, substantially better than the parent's 9213.83, indicating that for the 28 short-lag origins the last observed value is a superior predictor to the 52-week-prior value. The parent applies seasonal naive uniformly, discarding the recency signal that makes persistence strong on short-lag origins.",
      "implementation_instructions": "1. Read ./input/task.json to get target_end_date. Read ./input/history.csv, parse dates, sort ascending. 2. Compute last_obs_date = max(history['date']). Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: prediction = float(last row admissions) (persistence). 4. If lag_days > 28: compute seasonal_date = target_end_date - 364 days. Find the observation closest to seasonal_date within ±28 days (use ±14 first, widen to ±28 if no match). prediction = that observation's admissions. 5. Fallback: if no observation within ±28 days of seasonal_date, use mean of observations in the same calendar month ±1 month as target_end_date (any year). If that set is empty, use overall mean. If history is empty, prediction = 0. 6. Clamp to nonnegative finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "lag_days = (2024-11-23 - 2024-11-09).days = 14 <= 28, so the persistence branch is taken and prediction equals 2516 (the last observed value on 2024-11-09)."
      }
    },
    {
      "title": "Smoothed multi-week seasonal reference for long-lag origins",
      "hypothesis": "A single observation at the exact 52-week-prior date is a noisy estimate of the seasonal level. Averaging all observations within ±14 days of the seasonal date reduces variance by pooling 3-4 weekly readings around the target week, yielding a more stable seasonal anchor. This refinement is most impactful for long-lag origins where the seasonal value is the sole forecast signal and a single noisy week could over- or under-shoot the true seasonal level.",
      "rationale": "In the long_lag fixed input, the calendar row 2023-11-18 has value 3422, but adjacent weeks in the same season likely differ by hundreds of admissions due to week-to-week noise in flu admissions. The parent's point estimate inherits this full noise, whereas a 3-4 week average smooths it while preserving the seasonal level signal.",
      "implementation_instructions": "1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort ascending. 2. Compute last_obs_date = max(history['date']). Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: prediction = float(last row admissions) (persistence, same as parent hybrid). 4. If lag_days > 28: compute seasonal_date = target_end_date - 364 days. Select all rows where |row_date - seasonal_date| <= 14 days. If at least one such row exists: prediction = mean of their admissions values. 5. Fallback if no rows within ±14 days: widen to ±28 days and take the mean of those. If still none, fall back to mean of observations in the same month ±1 month as target_end_date (any year). If that set is empty, use overall mean. If history is empty, prediction = 0. 6. Clamp to nonnegative finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"],
        "expected": "lag_days = (2024-11-16 - 2024-04-27).days = 203 > 28, so the smoothed seasonal branch is taken. seasonal_date = 2023-11-18. The prediction equals the mean of all history observations within ±14 days of 2023-11-18 (including the value 3422 on 2023-11-18), which must be a finite positive number distinct from the single-point value 3422 unless it is the only observation in the window."
      }
    }
  ]
}