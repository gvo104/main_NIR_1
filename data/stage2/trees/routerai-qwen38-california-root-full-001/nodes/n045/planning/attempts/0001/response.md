{
  "directions": [
    {
      "title": "Short-lag persistence with trend guard",
      "hypothesis": "Using the last observation as the short-lag base (persistence) outperforms the mean-of-4 because flu admissions in active seasons exhibit momentum; the mean lags the current level. Expected effect: reduces short-lag MAE by ~10-20 points per origin across the 28 short-lag origins, improving overall MAE from ~781 toward ~600.",
      "rationale": "The persistence baseline (n000) achieves MAE 525.77 versus the parent's 781.01. Since 28 of 35 origins are short-lag (14-day gap), the parent's mean-of-last-4 short-lag branch is the dominant error source. The last observation captures the current level better than a 4-week average when the series is trending.",
      "implementation_instructions": "Replace the short-lag branch (lag_days <= 28) as follows: 1) prediction = float(df['admissions'].iloc[-1]) (the last observation). 2) If not finite or < 0, fallback to 0.0. Keep the long-lag branch unchanged from the parent (prior-year anchor with low-base guard at threshold 30). Required inputs: history.csv (date, admissions columns), task.json (target_end_date). Fallback: if n==0, prediction=0.0. No new dependencies needed.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Prediction equals 142.0 (the last observation on 2024-11-09), not the mean of last 4 which would be 107.75."
      }
    },
    {
      "title": "Long-lag multi-week prior-year anchor average",
      "hypothesis": "Averaging all prior-year observations within ±7 days of the target date (instead of using only the single closest observation) provides a more stable seasonal anchor by smoothing week-to-week noise in the prior season. Expected effect: reduces variance in long-lag forecasts, particularly when the single closest point is an outlier relative to its neighbors. Should improve or maintain long-lag MAE across the 7 gap origins.",
      "rationale": "The parent selects a single observation closest to prior_target_date. In the long_lag control case, 2023-11-18=360 is used directly. The short_lag calendar_rows show 2023-11-11=231 and 2023-11-25=459 bracketing that period, indicating significant week-to-week variation in the prior season. A 3-week window average would be more robust to single-week anomalies.",
      "implementation_instructions": "Modify only the py_target_value computation in the long-lag branch (lag_days > 28): 1) prior_target_date = target_end_date - 364 days. 2) Find all rows where |date - prior_target_date| <= 7 days. 3) If count >= 1: py_target_value = mean of their admissions. 4) If count == 0: expand to |date - prior_target_date| <= 21 days and use the single closest (existing fallback). 5) If still none or nonfinite or <= 0: use overall median fallback (unchanged). Keep steps 4-9 of the parent (current_ref, prior_ref_value, guard at 30, ratio scaling with clip [0.75,1.25]) unchanged. Required inputs: history.csv, task.json. Fallback: if no observations within 21 days of prior_target_date, use overall median of all admissions, else last observation, else 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"],
        "expected": "The low-base guard triggers (prior_ref_value=26 < 30), so prediction equals the window-average py_target_value (mean of prior-year obs within ±7d of 2023-11-18), which is >= 360 if 2023-11-11 is also in this case's history, or exactly 360 if it is the only obs in the window. In all cases prediction is finite and nonnegative."
      }
    }
  ]
}