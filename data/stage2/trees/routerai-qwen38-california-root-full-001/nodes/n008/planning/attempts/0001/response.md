{
  "directions": [
    {
      "title": "Short-lag latest-value persistence with seasonal long-lag",
      "hypothesis": "The 28 lag-14 origins dominate MAE. Compared with persistence (525.77) and the 3-week slope (541.11), the parent's seasonal-ratio short forecast (589.21) is worse, so the latest released admissions are the safer short-horizon level signal. Use the last observation for lag_days <= 28 and keep the parent's prior-year seasonal rule for the seven 161-203 day gaps.",
      "rationale": "The fixed short_lag case has a current recent path ending 2024-11-09=142 while the prior-year target is 2023-11-25=459; the parent's 4-week-mean seasonal ratio discards the latest value's weight and can overstate in this level regime. The aggregate score already shows persistence outperforming the parent.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv, sort by date. If n==0 or no finite admissions, write 0. Otherwise compute lag_days=(target_end_date-last_date).days. If lag_days<=28: prediction=last finite admissions. Else: prior_date=target_end_date-timedelta(364); select the closest finite historical row; if its date distance is <=21 days, prediction=that admissions, otherwise prediction=mean of finite admissions in the last min(4,n) rows, or 0 if none. If prediction is not finite, use the median of finite admissions, else 0, then max(0). Write {'prediction': float(prediction)}. No learned model is used; the program is deterministic and O(n).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "lag_days=14 selects the short branch, so the output equals the last released observation 2024-11-09 admissions=142."
      }
    },
    {
      "title": "Long-lag damped seasonal blend",
      "hypothesis": "For the seven long-lag origins, prior-year same-week encodes season but ignores the current level in the last released spring weeks. A 50/50 blend of the prior-year same-week value and the last observation should reduce long-lag MAE by bounding error between pure seasonal persistence and pure current-level persistence, while leaving short-lag as latest-value persistence.",
      "rationale": "Fixed long_lag target 2024-11-16 has an available prior-year observation 2023-11-18=360 and last released observation 2024-04-27=151; the parent's long branch uses only 360 and discards the current level, whereas pure persistence would use only 151.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv, sort by date. If n==0 or no finite admissions, write 0. Compute lag_days=(target_end_date-last_date).days. If lag_days<=28: prediction=last finite admissions. If lag_days>28: prior_date=target_end_date-timedelta(364); find the closest finite historical row; if its date distance is <=21 days, py_val=its admissions, else py_val=None. last_val=last finite admissions. If both py_val and last_val are available: prediction=0.5*py_val+0.5*last_val. Else use whichever is available; if none, prediction=0. No division is used, so no zero-denominator case is possible. If prediction is not finite, use the median of finite admissions, else 0, then max(0). Write {'prediction': float(prediction)}.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "lag_days=203 selects long branch; closest prior-date observation is 2023-11-18=360 and last observation is 2024-04-27=151, so prediction=0.5*360+0.5*151=255.5."
      }
    }
  ]
}