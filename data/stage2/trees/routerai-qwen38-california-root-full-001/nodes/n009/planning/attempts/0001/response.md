{
  "directions": [
    {
      "title": "Short-lag latest-week persistence",
      "hypothesis": "For the 28 origins with target_lag_days=14, the last published week is closest to target_end_date and should dominate a one-week-ahead point forecast. Replacing the parent's mean of the last four weeks with the last observation should reduce MAE when the recent path is turning, such as short_lag where 2024-11-09=142 follows 2024-10-19=70 and 2024-10-26=130.",
      "rationale": "n000 persistence baseline has lower MAE (525.77) than n003 (541.11) and n009 (782.26), and short-lag origins are 28/35, so the parent's 4-week mean in the short-lag branch is a plausible source of excess error; the fixed short_lag case shows a volatile recent sequence 70,130,89,142.",
      "implementation_instructions": "Modify the parent program only in the branch where lag_days=(target_end_date-last_obs_date).days is <=28. Read ./input/task.json and ./input/history.csv, sort by date, and compute lag_days. If history is empty, write prediction 0. If lag_days<=28 and n>=1, set prediction to the admissions value of the last row (2024-11-09 in the check case); if that value is not finite/nonnegative, set prediction to 0. If lag_days>28, retain the parent long-lag branch, including its closest prior-year anchor and zero-denominator fallbacks, or if implementing standalone use the closest prior-year observation within 21 days, else overall median, else 0. Clamp the final value to finite nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-10-26",
          "2024-10-19"
        ],
        "expected": "Because target_lag_days=14 triggers the short-lag branch and the last released row is 2024-11-09 with admissions=142, the prediction is exactly 142."
      }
    },
    {
      "title": "Conservative contemporaneous seasonal index",
      "hypothesis": "For the 7 origins with target lag >160 days, the prior-year same-week anchor is useful, but the parent's all-history median ratio mixes unrelated seasons and can produce unstable long-lag forecasts. A clipped and shrunken ratio from the current released recent weeks to the prior-year same calendar weeks should keep the seasonal anchor while using the current-season information the parent discards, reducing extreme long-lag MAE when interannual intensity is uncertain.",
      "rationale": "long_lag has last released observation 2024-04-27=151, target_end_date=2024-11-16 (lag 203), and released prior-year rows 2023-11-18=360 and 2023-04-29=26; the parent instead uses current_median over all 83 rows and a plus/minus 182-day window around 2023-11-18.",
      "implementation_instructions": "Read task.json and history.csv; sort by date. If n==0 write 0. If lag_days<=28, retain the parent short-lag mean of last min(4,n) observations, with fallback to last obs then 0. If lag_days>28: prior_target_date=target_end_date-364d; choose the closest history date within 21 days as py_target_val. If none or py_target_val<=0, fallback to overall median if finite positive, else last obs if finite nonnegative, else 0. Otherwise form current_window as the last min(4,n) observations and prior_window as all observations within 21 days of each current_window date minus 364 days. If len(current_window)>=4 and len(prior_window)>=4 and median(prior_window)>0 and median(current_window)>0, raw=median(current_window)/median(prior_window); adj=1+0.25*(raw-1); clip adj to [0.75,1.25]; prediction=py_target_val*adj. If any prerequisite fails, prediction=py_target_val. Clamp the final value to finite nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "Because target_end_date-364d matches released row 2023-11-18=360, the long-lag branch uses py_target_val=360; with the current 2024-04-27 recent window and prior 2023-04-29 same-season row, the adjusted forecast is 360 times a clipped factor in [0.75,1.25], so the output is finite and in [270,450]."
      }
    }
  ]
}