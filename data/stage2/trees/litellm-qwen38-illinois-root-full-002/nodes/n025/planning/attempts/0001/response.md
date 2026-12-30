{
  "directions": [
    {
      "title": "Rising-trend short-lag extrapolation",
      "hypothesis": "When target_lag_days <= 28 and the last three released weeks are strictly increasing, the target week is in a rising phase, so a least-squares slope over the last three weeks should beat pure persistence; otherwise keep persistence to protect flat/descending origins. Expected effect: less under-forecasting on rising pre-season origins while preserving the parent's strong short-lag behavior elsewhere.",
      "rationale": "short_lag recent_rows contain 2024-10-26=12, 2024-11-02=27, and 2024-11-09=34, a monotone rise that the parent's persistence branch discards.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, write 0. Compute last_date and target_lag_days=(target_end_date-last_date).days. If target_lag_days > 28, use the parent long-lag 52-week analogue unchanged. If <=28, base=last admissions. Take the last 3 rows. If there are at least 3, admissions are strictly increasing, and the date span >0, fit a least-squares slope per day over those 3 points. If slope > 0, raw=base+slope*target_lag_days. Let S be the admissions value closest to target_end_date-364 within 14 days, if available. cap=max(base,S) when S exists; otherwise cap=base+3*(max(last3)-min(last3)). If cap<base, cap=base. prediction=min(raw,cap). Fallback to base if fewer than 3 rows, not strictly increasing, span<=0, slope<=0, target_lag_days<=0, or any value is nonfinite. Clip to finite nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Strict-rise short-lag branch triggers on 12,27,34 and the forecast is >34."
      }
    },
    {
      "title": "Shrunk level-shift correction for 52-week long-lag analogue",
      "hypothesis": "When target_lag_days > 28, the 52-week analogue captures timing but ignores the latest completed season's level. A heavily shrunk log ratio between the last released week and the same week 52 weeks earlier should correct persistent level bias on the seven long-lag origins; when the ratio is unavailable or near 1, the parent 52-week analogue is retained.",
      "rationale": "long_lag contains last released 2024-04-27=86 and the same week 52 weeks earlier 2023-04-29=19, a large level difference not used by the parent's 52-week anchor 2023-11-18=72.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If empty, write 0. If target_lag_days <=28, use parent persistence. If >28, first compute parent anchor A: closest observation to target_end_date-364 within 7 days, else within 14 days, else median of target month, else overall median, else 0. For level shift, C=last admissions, last_date=last date, p_date=last_date-364 days, P=closest admissions to p_date within 7 days, else within 14 days. If P exists and P>0 and C>=0 and A is finite: if C==0 set adj=0.5; else adj=exp(0.25*log(C/P)); clip adj to [0.5,2.0]; prediction=A*adj. Fallbacks: if P missing or P<=0, adj=1; if A is 0, prediction=0; if nonfinite, use parent A; final clip finite nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "Log-ratio correction branch uses C=86, P=19, A=72; adj is between 1 and 2, so forecast is >72 and <=144."
      }
    }
  ]
}