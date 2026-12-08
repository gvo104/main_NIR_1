{
  "directions": [
    {
      "title": "Regime switch: persistence for short-lag, annual analogue for long-lag",
      "hypothesis": "When target_lag_days ≤ 14 (28 of 35 origins), the most recent observation is a stronger predictor than the annual analogue because only 2 weeks separate them and the seasonal state has not shifted. When target_lag_days > 14 (7 origins), the annual analogue is preferred because the recent value belongs to a different season. Expected MAE reduction concentrated on the 28 short-lag origins with minimal change on the 7 long-lag origins.",
      "rationale": "The persistence baseline (n000) achieved MAE 6332.71 versus the parent's 9213.83, indicating the annual analogue is systematically hurt in the short-lag regime where the last observation is only 2 weeks before the target and the seasonal reference from 364 days prior is stale.",
      "implementation_instructions": "1. Read ./input/task.json to obtain target_end_date. Read ./input/history.csv, parse dates, sort by date. 2. Compute target_lag_days = (target_end_date - last_observed_date).days. 3. If target_lag_days <= 14: set prediction = float(last_row['admissions']). 4. Else (long-lag): if len(df) >= 55, compute target_minus_52 = target_end_date - pd.Timedelta(days=364), find the row with date closest to target_minus_52, set prediction = that row's admissions. If len(df) < 55, set prediction = float(df['admissions'].median()). 5. Clamp: prediction = max(0.0, prediction). 6. Write {'prediction': prediction} to ./working/prediction.json. Fallback: if history has 0 rows, write 0.0. If 1 row, use that row's value regardless of lag.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "prediction equals 2516.0 (the admissions value at the last available observation 2024-11-09, since target_lag_days=14 triggers the persistence branch)"
      }
    },
    {
      "title": "Short-term linear trend extrapolation for short-lag origins",
      "hypothesis": "During the flu season ramp-up, weekly admissions follow an accelerating upward trend. Fitting an ordinary least-squares linear trend to the last 4–6 observations and extrapolating to the target date captures this momentum, producing a forecast above the last observed value. This should reduce MAE on short-lag origins in the rising phase of the season compared to both pure persistence and the annual analogue, because it uses the trajectory shape that both discard.",
      "rationale": "In the short_lag fixed input, the last six observations (287, 261, 548, 1070, 1440, 2516) show a clear positive and accelerating trend, indicating the system is in a growth phase where the next value is expected to exceed the last observed value of 2516.",
      "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv; sort by date. 2. Compute target_lag_days = (target_end_date - last_date).days. 3. If target_lag_days <= 14 and len(df) >= 4: take the last min(6, len(df)) rows. Let x = 0,1,...,n-1 (integer week indices) and y = corresponding admissions. Fit y = a + b*x via numpy.polyfit(x, y, 1). Compute x_target = n-1 + round(target_lag_days / 7). prediction = a + b * x_target. If prediction < 0, set prediction = 0.0. 4. If target_lag_days > 14: use the parent's annual-analogue logic (closest date to target_end_date - 364; fallback to median if fewer than 55 rows). 5. Fallback: if len(df) < 4, use the last observed value. If the fitted slope b < 0 (declining trend), fall back to the last observed value to avoid extrapolating a decrease into a potentially still-declining future. 6. Write {'prediction': prediction} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "prediction is strictly greater than 2516.0 because the OLS slope over the last 6 observations is positive (~434/week) and extrapolation 2 weeks forward yields approximately 2975"
      }
    }
  ]
}