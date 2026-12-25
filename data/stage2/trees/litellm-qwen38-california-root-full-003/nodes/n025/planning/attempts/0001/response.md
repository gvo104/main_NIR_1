{
  "directions": [
    {
      "title": "Short-lag linear trend extrapolation",
      "hypothesis": "For short-lag origins (lag ≤ 28 days), a linear trend extrapolation from the last 6 observations captures within-season momentum (ramp-up or ramp-down) and reduces MAE compared to pure persistence, which assumes zero change over the forecast horizon.",
      "rationale": "The short_lag case shows a clear upward trend: 30, 30, 70, 130, 89, 142 over the last 6 weeks. Persistence gives 142, but the positive OLS slope (~+23/week) indicates the next 2 weeks will be higher, making persistence an underpredictor during the seasonal ramp.",
      "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv (date, admissions). Sort by date. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. If target_lag_days <= 28 (short-lag): take the last n = min(6, len(df)) observations. Assign x = 0,1,...,n-1 and y = admissions. Fit OLS via np.polyfit(x, y, 1) to get slope and intercept. Compute weeks_ahead = target_lag_days / 7.0. prediction = intercept + slope * ((n - 1) + weeks_ahead). Clamp to max(0.0, prediction). 4. If target_lag_days > 28 (long-lag): compute anchor = target_end_date - timedelta(days=364). Find the single row in df whose date is closest to anchor (minimum absolute day difference). prediction = that row's admissions. 5. Fallbacks: if len(df) == 0, prediction = 0.0. If n < 2, fall back to persistence (last value). If slope or intercept is NaN or infinite, fall back to persistence. Enforce nonnegative and finite before writing.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "prediction > 142 (the last observation) because the OLS slope over the last 6 weeks is positive (~+23/week) and the extrapolation extends 2 weeks beyond the final point."
      }
    },
    {
      "title": "Long-lag multi-year seasonal median",
      "hypothesis": "For long-lag origins (lag > 28 days), taking the median of the closest-to-anchor observations across all available years (not just the most recent) reduces the variance of the seasonal forecast when a single year is an outlier, lowering MAE on origins where the most recent season was atypical.",
      "rationale": "The long_lag case has 83 rows spanning ~2.3 years (2022-10-01 to 2024-04-27), so at most 2 November observations exist in the history. The 2023-11-18 value of 360 may be an outlier relative to the 2022-11 value; the median across both years is more robust than a single point.",
      "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv. Sort by date. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. If target_lag_days > 28 (long-lag): compute base_anchor = target_end_date - timedelta(days=364). For k = 0, 1, 2, ...: target_date_k = base_anchor - timedelta(days=364*k). If target_date_k is before df['date'].iloc[0], break. Find the row in df whose date is closest to target_date_k within ±14 days (minimum absolute day difference among rows satisfying |date - target_date_k| <= 14 days). If found, append its admissions to a list. If the list is non-empty, prediction = np.median(list). If the list is empty, prediction = float(df['admissions'].mean()). 4. If target_lag_days <= 28 (short-lag): prediction = float(df['admissions'].iloc[-1]) (persistence). 5. Fallbacks: if len(df) == 0, prediction = 0.0. If df['admissions'].mean() is NaN (empty or all-NaN), prediction = 0.0. Enforce nonnegative and finite before writing.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "prediction equals the median of available seasonal anchor values; with 2023-11-18=360 as the k=0 anchor and a 2022-11 value present in the 83-row history, the result