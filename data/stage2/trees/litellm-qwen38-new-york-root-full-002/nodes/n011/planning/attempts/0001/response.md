{
  "directions": [
    {
      "title": "Seasonal intensity scaling for long-lag annual analogue",
      "hypothesis": "The ratio of the target year's peak admissions to the prior year's peak captures year-to-year flu season intensity variation. Scaling the annual analogue by this ratio should improve long-lag forecasts when seasons differ in magnitude, which is common in influenza.",
      "rationale": "In the long_lag case, the 2024 spring peak reaches 411 (2024-04-06) while the annual analogue at 2023-11-18 is only 123. The parent uses 123 directly, discarding the information that the 2024 season is developing at a different intensity than 2023.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute lag_days = (target_end_date - last_observed_date).days. 3. If lag_days <= 60: forecast = last observed value (persistence, same as parent). 4. If lag_days > 60: a) analogue_date = target_end_date - 364 days. b) Find the observation with date closest to analogue_date; call its value 'analogue_val'. If no observation exists within 28 days of analogue_date, use the median of all observations as analogue_val. c) Compute current_peak = max admissions among all observations where date.year == target_end_date.year. d) Compute prev_peak = max admissions among all observations where date.year == target_end_date.year - 1. e) If current_peak > 0 and prev_peak > 0: scale = min(max(current_peak / prev_peak, 0.5), 2.0); forecast = analogue_val * scale. f) Fallback: if either peak is 0 or no observations exist for that year, forecast = analogue_val (unscaled). 5. Clamp forecast to >= 0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-06", "2024-04-27"],
        "expected": "Long-lag branch taken (lag=203>60). Forecast equals 123 (value at 2023-11-18) multiplied by clip(peak_2024/peak_2023, 0.5, 2.0). Since peak_2024 >= 411, if peak_2023 < 411 the forecast exceeds 123."
      }
    },
    {
      "title": "Mean of last 3 observations for short-lag",
      "hypothesis": "Averaging the last 3 weekly observations reduces sensitivity to single-week spikes or dips while retaining responsiveness to the seasonal trend. This should lower MAE on short-lag origins where the last value is an outlier relative to the recent 2-3 week trend.",
      "rationale": "In the short_lag case, the last 6 values are 7, 0, 5, 7, 15, 55. The jump from 15 to 55 (a 3.7x increase in one week) suggests the last value may be a spike. The mean of the last 3 (7, 15, 55) = 25.67 is more robust than pure persistence (55) while still reflecting the upward trend.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute lag_days = (target_end_date - last_observed_date).days. 3. If lag_days <= 60: a) If len(df) >= 3: forecast = mean of the last 3 admissions values. b) If 1 <= len(df) < 3: forecast = mean of all available admissions. c) If len(df) == 0: forecast = 0.0. 4. If lag_days > 60: use the same annual analogue logic as the parent (windowed mean around analogue_date with fallback hierarchy). 5. Clamp forecast to >= 0. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Short-lag branch taken (lag=14<=60). Forecast = mean of last 3 observations = (7 + 15 + 55) / 3 = 25.67."
      }
    }
  ]
}