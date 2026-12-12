{
  "directions": [
    {
      "title": "Lag-conditional: recent window for short lag, seasonal for long lag",
      "hypothesis": "The parent's 52-week analogue is uninformative for the 28 short-lag origins (14d gap) where recent observations are in the same season and capture current level. Switching to a recent-window mean when the last observation is within 21 days of target_end_date should reduce MAE on those origins from ~897 toward the persistence baseline of ~526, while preserving the seasonal mechanism for the 7 long-lag origins where it is genuinely useful.",
      "rationale": "The parent (MAE 896.86) is worse than the persistence baseline (MAE 525.77) despite having a valid seasonal mechanism. Since 28 of 35 origins have only a 14-day lag, the 52-week analogue is being applied in situations where the last observation is one week before target and far more predictive. The short_lag fixed input shows recent values (30, 30, 70, 130, 89, 142) clearly in the same seasonal phase as the target, while the calendar analogue (2023-11-25 = 459) reflects a much higher prior-year peak.",
      "implementation_instructions": "1. Read task.json to get target_end_date; read history.csv and sort by date. 2. Compute last_obs_date = df['date'].iloc[-1]; lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 21: forecast = mean of last min(4, len(df)) admissions values (recent window). 4. If lag_days > 21: compute analogue_date = target_end_date - 364 days; find closest observation within ±7 days of analogue_date and use its value (parent's mechanism). 5. Fallback for step 4: if no observation within ±7 days, use median of observations in the same calendar month of the prior year. 6. Fallback for step 5: overall median of all history. 7. Ensure forecast is finite and nonnegative. 8. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Lag is 14 days (<=21), so the recent-window branch is taken. Forecast equals mean of last 4 observations: (70+130+89+142)/4 = 107.75."
      }
    },
    {
      "title": "Year-over-year intensity-scaled seasonal analogue",
      "hypothesis": "The parent uses a single unscaled 52-week analogue value, which fails when influenza season intensity changes year-over-year. Scaling the seasonal value by the ratio of current recent level to the prior-year same-period level corrects for inter-annual variation. For long-lag origins (161-203d gap) where the seasonal value is the primary signal, this should reduce error when the current season is stronger or weaker than the prior year.",
      "rationale": "The long_lag fixed input shows the 52-week analogue at 2023-11-18 = 360, but the current season's recent level (mean of last 4: 158.25) is substantially lower. If the prior-year level at the same relative seasonal position was also around 360, the ratio would be ~0.44, yielding a scaled forecast of ~158 rather than 360. The parent's unscaled 360 would be a large overestimate for a milder current season. The short_lag case similarly shows 2023-11-25 = 459 vs. current recent level ~108, indicating a much milder 2024 season.",
      "implementation_instructions": "1. Read task.json for target_end_date; read and sort history.csv. 2. Compute analogue_date = target_end_date - 364 days. Find closest observation within ±7 days; use its value as seasonal_value. Fallback: median of same calendar month in prior year; then overall median. 3. Compute recent_level = mean of last min(4, len(df)) admissions. 4. Compute prior_period_date = analogue_date - 28 days (one month before the analogue). Find observations within ±14 days of prior_period_date; compute prior_level = their mean. 5. If prior_level > 0: ratio = recent_level / prior_level; forecast = seasonal_value * ratio. 6. Fallback if prior_level == 0 or no observations found in step 4: forecast = seasonal_value (unscaled, parent's behavior). 7. Clip forecast to [0, infinity). Ensure finite. 8. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-06", "2024-04-13", "2024-04-20", "2024-04-27"],
        "expected": "Analogue date is 2023-11-18 (calendar row confirms 360). Prior-period date is 2023-10-21; if observations exist near that date with a positive mean, the scaling branch is taken and forecast = 360 * (recent_level / prior_level). If no observations near 2023-10-21 exist, the fallback branch yields forecast = 360."
      }
    }
  ]
}