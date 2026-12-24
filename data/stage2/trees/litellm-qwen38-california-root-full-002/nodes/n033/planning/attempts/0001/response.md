{
  "directions": [
    {
      "title": "Multi-horizon adaptive momentum",
      "hypothesis": "Comparing 1-week and 4-week momentum reveals whether the flu trend is accelerating or decelerating; adapting the extrapolation coefficient (0.6 accelerating, 0.3 decelerating, 0 mixed) captures momentum without over-extrapolating, expected to reduce MAE on the 28 short-lag origins compared to the parent's fixed 8-week OLS which underperforms n006's simpler 2-point trend.",
      "rationale": "The parent's 8-week OLS trend (MAE 683.04) underperforms n006's 2-point trend with fixed beta=0.3 (MAE 465.70), indicating the longer window overfits local noise; an adaptive rule that modulates extrapolation strength based on momentum consistency should outperform both fixed approaches by responding to regime changes in the flu season.",
      "implementation_instructions": "1. Read ./input/history.csv (parse date column), sort by date. Read ./input/task.json for target_end_date. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days <= 28 (short-lag): If n < 5, forecast = last_obs. Otherwise: m1 = y[-1] - y[-2]; m4 = (y[-1] - y[-5]) / 4.0. If m1 and m4 have the same sign (both > 0 or both < 0) and abs(m1) > abs(m4): forecast = y[-1] + 0.6 * m1 (accelerating). Elif same sign and abs(m1) <= abs(m4): forecast = y[-1] + 0.3 * m1 (decelerating/steady). Else (opposite signs or either is zero): forecast = y[-1] (mixed, persistence). 4. If gap_days > 28 (long-lag): analogue_date = target_end_date - 364 days. Find closest history row within 14 days; if found use its value, else median of last 4 obs, else last_obs. 5. Clip forecast to max(0, forecast). If not finite, use last_obs. 6. Write {\"prediction\": forecast} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-19"],
        "expected": "m1 = 142-89 = 53, m4 = (142-70)/4 = 18; both positive and |m1|>|m4|, so accelerating branch: forecast = 142 + 0.6*53 = 173.8"
      }
    },
    {
      "title": "Median seasonal analogue window",
      "hypothesis": "Using the median of all observations within ±10 days of the annual analogue date reduces forecast variance on the 7 long-lag origins compared to the parent's single-point lookup, because week-to-week variability around the flu peak (e.g., 231, 360, 459 in consecutive weeks) can bias a single point substantially.",
      "rationale": "The calendar rows reveal high variability around the November peak: 2023-11-11=231, 2023-11-18=360, 2023-11-25=459; the parent's single closest-row approach is sensitive to which exact week is selected, while a median over the window is robust to single-week anomalies.",
      "implementation_instructions": "1. Read ./input/history.csv (parse date), sort by date. Read ./input/task.json for target_end_date. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days > 28 (long-lag): analogue_date = target_end_date - Timedelta(days=364). Collect all rows where abs(row.date - analogue_date) <= 10 days. If count >= 1: forecast = median of their admissions. If no rows within 10 days: find closest row within 21 days and use its value. If no row within 21 days: if n >= 4 use median of last 4 obs, else last_obs. 4. If gap_days <= 28 (short-lag): use parent logic unchanged. K=8, fit OLS on last min(8,n) obs, project one step. Compute seasonal correction from closest row to (target_end_date - 364 days) within 21 days using same K-window OLS. forecast = trend_proj + seasonal_correction. If no analogue within 21 days, forecast = trend_proj. If n < 4, forecast = last_obs. 5. Clip to max(0, forecast). If not finite, use last_obs. 6. Write {\"prediction\": forecast} to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"],
        "expected": "Analogue date = 2024-11-16 - 364d = 2023-11-18; history rows within ±10 days include 2023-11-11(231), 2023-11-18(360), 2023-11-25(459); median = 360"
      }
    }
  ]
}