{
  "directions": [
    {
      "title": "Lag-aware dispatch: persistence for short-lag, analogue for long-lag",
      "hypothesis": "The parent's 532.71 MAE is inflated because it applies the empirical seasonal analogue to all 35 origins, including the 28 short-lag (14-day) origins where the last observation is a far better predictor than last year's same week. The persistence baseline (MAE 370.46) confirms that recent observations dominate at 14-day lead. Dispatching to persistence when target_lag_days <= 28 should recover ~370 on those 28 origins while retaining the analogue's advantage on the 7 long-lag origins, yielding an overall MAE well below 532.",
      "rationale": "The persistence baseline (n000) achieves MAE 370.46, which is 162 points better than the parent (532.71). Since 28 of 35 origins have only a 14-day gap, the parent's analogue mechanism (looking ~365 days back) is likely degrading performance on the majority of origins by ignoring the highly informative last observation.",
      "implementation_instructions": "1. Read task.json to get target_end_date and history.csv. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: prediction = last observed admissions value (persistence). 4. If lag_days > 28: use the existing empirical analogue (find history row closest to target_end_date - 365 days; if within 21 days use that value, else fall back to sinusoid). 5. Clip to max(0, pred). Fallback: if history is empty, predict 0. No new inputs required beyond existing history.csv and task.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "prediction equals 55 (the last observed value on 2024-11-09), not approximately 178 from the 2023-11-25 analogue"
      }
    },
    {
      "title": "Windowed empirical analogue for long-lag origins",
      "hypothesis": "For long-lag origins (161-203 day gaps), the single nearest observation to the one-year-prior date can be noisy (a single week's admissions fluctuates). Averaging all history rows within ±14 days of target_end_date minus 365 days captures the seasonal peak level more robustly, reducing variance from one-week anomalies while preserving the seasonal signal.",
      "rationale": "The parent uses only the single closest row to target_last_year. In the long_lag case, 2023-11-18 has 123 admissions; adjacent weeks in the same flu season likely have similar magnitudes. A small window average smooths single-week noise and provides a more stable estimate of the seasonal level at the target date.",
      "implementation_instructions": "1. Read task.json and history.csv as before. 2. Compute lag_days; if lag_days > 28 (long-lag branch): compute target_last_year = target_end_date - 365 days. 3. Select all history rows where |row_date - target_last_year| <= 14 days. 4. If at least one row is in this window, prediction = mean of their admissions values. 5. If no rows in the window (data gap), fall back to sinusoid (existing logic: 2 harmonics for >=100 rows, 1 harmonic for 52-99, nearest-observation for <52). 6. Clip to max(0, pred). Fallback for zero rows in window: use sinusoid. No new inputs required.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"],
        "expected": "prediction is the mean of all history rows within ±14 days of 2023-11-16 (includes 2023-11-18=123 and any adjacent weeks present in the 83-row history), not just the single nearest value of 123"
      }
    }
  ]
}