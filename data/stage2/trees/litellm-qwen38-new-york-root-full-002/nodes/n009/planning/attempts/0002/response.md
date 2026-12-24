{
  "directions": [
    {
      "title": "Lag-aware persistence-analogue switch",
      "hypothesis": "28 of 35 origins have a 14-day gap where the last observation is the strongest signal; 7 origins have 161-203 day gaps where a seasonal analogue is needed. Switching the forecasting strategy based on data freshness should substantially reduce MAE versus the parent's uniform ratio-scaled analogue, which degrades short-lag performance.",
      "rationale": "The persistence baseline (n000) achieves MAE 370.46, well below the parent's 461.78, indicating the parent's seasonal mechanism actively hurts on the 28 short-lag origins where the last value is the best available predictor.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute gap_days = (target_end_date - history['date'].iloc[-1]).days. 3. If gap_days <= 21: forecast = float(history['admissions'].iloc[-1]). 4. Else: compute analogue_date = target_end_date - 364 days; find the row in history with date closest to analogue_date; if the absolute date difference is <= 28 days, set A = that row's admissions; otherwise set A = median of all admissions. forecast = A. 5. Clip to max(0, forecast). 6. Write prediction.json. Fallback: if history is empty, output 0. No learned parameters; fully deterministic; runs in <1 second.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "gap = 14 days <= 21, so the method takes the persistence branch and outputs 55 (the admissions value on 2024-11-09, the last row)."
      }
    },
    {
      "title": "Multi-year seasonal median for long lag",
      "hypothesis": "For the 7 long-lag origins, the parent's ratio scaling uses values from a different season (e.g., April peak) to adjust a November target, injecting noise. Replacing the single analogue + ratio with the median of all available years' observations at the target's calendar position is more robust to single-year outliers and avoids cross-season ratio distortion.",
      "rationale": "In the long_lag fixed input, the recent rows are from March-April 2024 (peak flu, values 357-411) while the target is November 2024; the parent's ratio would divide peak-season values by last year's peak-season values, which has no reliable relationship to November intensity. The calendar row 2023-11-18 (123) is a much more direct signal.",
      "implementation_instructions": "1. Read task.json and history.csv. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days <= 21: forecast = last admissions value (persistence branch). 4. Else: for k = 1, 2, 3: compute candidate_date = target_end_date - 364*k days; find all history rows within +/-3 days of candidate_date; collect their admissions values. 5. If at least one value collected: forecast = median of collected values. 6. If no values found: forecast = median of all admissions in history. 7. Clip to max(0, forecast). 8. Write prediction.json. Fallback: empty history gives 0. Deterministic, no learned parameters, <1 second runtime.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "gap = 203 days > 21, so the method enters the seasonal branch. It searches for observations near 2023-11-18 (target - 364d) and finds 123; it also searches near 2022-11-20 (target - 728d) which should exist in history. The forecast is the median of those November values, not the April peak values (163, 217, 366) that the parent would use in its ratio."
      }
    }
  ]
}