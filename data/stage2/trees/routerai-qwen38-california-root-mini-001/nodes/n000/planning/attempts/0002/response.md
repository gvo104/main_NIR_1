{
  "data_analysis": "Observed: strong annual seasonality with Dec/Jan peaks (3159 in 22-23, 1763 in 23-24) and summer troughs (15-60). The 2023-24 season is ~55% milder than 2022-23. Short-lag histories end in the same season as target (rising: 30→142); long-lag histories end in spring (declining: 175→151) with 203-day gap to target. Two issue dates show minor data revisions (e.g., 2023-11-11: 231 vs 222), confirming independent snapshots. Hypotheses needing testing: (1) annual analogue at ~52wk lag captures target magnitude; (2) recent level is a reasonable short-horizon predictor; (3) linear trend over 6-8 weeks extrapolates usefully for 2 weeks. The 2024-11-23 target sits in the rising phase where all three signals should align.",
  "directions": [
    {
      "title": "Annual Analogue (52-Week Calendar Match)",
      "hypothesis": "Primary signal: seasonal recurrence. The value ~52 weeks before target_end_date captures the seasonal position. Expected to be most accurate for long_lag (203d gap) where recent levels are uninformative about the target season, and competitive for short_lag.",
      "rationale": "In long_lag, target 2024-11-16 maps to 2023-11-18 (360 admissions), a value in the same seasonal phase. The last obs (2024-04-27=151) is in spring and cannot reflect November magnitude without the analogue.",
      "implementation_instructions": "Step 1: Parse target_end_date from task.json. Step 2: Compute analogue_date = target_end_date - 364 days. Step 3: Find the row in history.csv whose date is closest to analogue_date (within ±3 days tolerance to account for Saturday alignment). Step 4: Forecast = that row's admissions value. Fallback: if no row within ±7 days of analogue_date exists, use the median of all rows in the same calendar month of the prior year. If no prior-year data at all, fall back to the overall median of history. Calendar alignment: dates are Saturdays; 364 days = exactly 52 weeks so the day-of-week matches automatically. Minimum data: at least 1 row in the prior year's corresponding month. No future data used.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "target_end_date=2024-11-16; analogue_date=2024-11-16-364d=2023-11-17; closest Saturday in history is 2023-11-18 with admissions=360. Forecast=360. Last obs 2024-04-27=151 confirms 203-day gap. For short_lag regime, the same formula yields 2023-11-25=459 for target 2024-11-23."
      }
    },
    {
      "title": "Naive Latest Observation",
      "hypothesis": "Primary signal: current level. The most recent observation is the best single predictor when the target is in the same seasonal phase (short_lag, 14d gap). Expected to underperform for long_lag where the season changes dramatically.",
      "rationale": "In short_lag, the series is in active flu season and rising (30,30,70,130,89,142). The last value 142 reflects current intensity and is only 2 weeks from target, making it a reasonable baseline.",
      "implementation_instructions": "Step 1: Read history.csv, parse dates. Step 2: Identify the row with the maximum date (last observation). Step 3: Forecast = that row's admissions value. Fallback: if history is empty, output 0. No calendar alignment needed beyond reading the last row. This model is regime-agnostic in implementation but its accuracy degrades with lag; for long_lag (203d) the forecast (151) will likely be far from the true November value (~300-500 range). The program should still produce this value as it is deterministic and valid. Minimum data: 1 row.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-10-26"],
        "expected": "Last row in short_lag history is 2024-11-09 with admissions=142. Forecast=142. The prior row 2024-10-26=130 confirms the series is in the same rising seasonal phase as target 2024-11-23, validating that the latest level is a relevant signal. For long_lag, the last row is 2024-04-27=151, which would be the forecast but is in a different season."
      }
    },
    {
      "title": "Linear Trend Extrapolation (6-Week Window)",
      "hypothesis": "Primary signal: short-term momentum. A linear fit to the last 6 observations captures the rate of change within a season. Expected to outperform naive when the series is in a clear trend (rising flu onset) and the horizon is short (14 days).",
      "rationale": "In short_lag, the last 6 values (30,30,70,130,89,142) show a clear upward trend with slope ≈23/week. Extrapolating 2 weeks gives ~184, capturing the accelerating onset that a flat naive (142) would understate.",
      "implementation_instructions": "Step 1: Read history.csv. Step 2: Take the last N=6 rows (or all rows if fewer than 6). Step 3: Assign x=0,1,...,N-1 to these rows in chronological order. Step 4: Fit OLS: y = a + b*x using numpy.polyfit(x, y, 1). Step 5: Compute target_week_index = (target_end_date - last_obs_date).days / 7.0. Step 6: x_target = (N-1) + target_week_index. Step 7: Forecast = a + b * x_target. Clamp to max(0, forecast). Fallback: if N<2, use naive (last value). If the fitted slope is negative and forecast<0, clamp to 0. For long_lag, target_week_index≈29, making extrapolation unreliable; the model will still produce a deterministic value but accuracy is not expected. Minimum data: 2 rows for a line fit.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-05", "2024-10-26", "2024-11-09"],
        "expected": "x=[0..5], y=[30,30,70,130,89,142]. slope=(6*1626-15*491)/(6*55-225)=2391/105≈22.77; intercept=(491-22.77*15)/6≈24.91. target_week_index=(2024-11-23-2024-11-09)/7=2. x_target=5+2=7. Forecast=24.91+22.77*7≈184.3→184. For long_lag, last 6 values [175,181,150,178,154,151] give slope≈-2.2, x_target≈5+29=34, forecast≈24.91+(-2.2)*34≈-50→clamped to 0, showing the model degrades gracefully via clamping."
      }
    }
  ]
}