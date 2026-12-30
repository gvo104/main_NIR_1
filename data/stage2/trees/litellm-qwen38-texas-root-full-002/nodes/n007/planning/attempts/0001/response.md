{
  "directions": [
    {
      "title": "52-week seasonal-ratio short-lag",
      "hypothesis": "At the 14-day short-lag origins, the target week is in the same seasonal phase as its 52-week-prior week. Adjusting that prior-year target by the ratio of the latest observed week to its 52-week-prior anchor captures interannual level shifts while avoiding least-squares trend overshoot; expect lower MAE on the 28 short-lag origins when recent level differs from the prior year.",
      "rationale": "The parent fits a 6-week linear trend for target_lag_days<=28 and discards prior-year anchors, while fixed short_lag supplies exact 52-week matches: target 2024-11-23 to 2023-11-25=534 and last 2024-11-09 to 2023-11-11=427.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date. target=pd.Timestamp(task['target_end_date']); cutoff=min(pd.Timestamp(task['issue_date']), target) if 'issue_date' in task else target. Keep rows with date <= cutoff, sort by date. If n==0, prediction=0. Otherwise last_date,last_val; lag_days=(target-last_date).days. Define closest(d): nearest history date to d within 14 calendar days, tie choose earliest, return admissions or None. If lag_days<=28: prior_target_val=closest(target-pd.Timedelta(weeks=52)); prior_anchor_val=closest(last_date-pd.Timedelta(weeks=52)); if prior_target_val is not None: if prior_anchor_val is not None and prior_anchor_val>0: prediction=prior_target_val*last_val/prior_anchor_val else prediction=prior_target_val; else prediction=median of last min(12,n) admissions. If lag_days>28: prior_target_val=closest(target-pd.Timedelta(weeks=52)); prediction=prior_target_val if prior_target_val is not None else median of last min(12,n) admissions. If prediction is nonfinite or <0, set 0. Write ./working/prediction.json as {\"prediction\": prediction}.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "lag=14 enters short branch; 52-week prior target=2023-11-25 (534), prior anchor=2023-11-11 (427), last=182, so prediction=534*182/427, about 227.6."
      }
    },
    {
      "title": "Persistence short-lag and bounded long-lag seasonal blend",
      "hypothesis": "The persistence ancestor had the lowest MAE in the supplied path, so 6-week trend extrapolation may add short-lag error; use the latest observation for lag<=28. For long-lag origins, retain the seasonal ratio intent but blend 50% with the prior-year target to reduce single-week ratio variance; expect lower MAE on the seven long-lag origins and more stable short-lag performance.",
      "rationale": "The supplied path shows the persistence baseline n000 had the lowest MAE (514.29) relative to the current parent (557.29), indicating trend extrapolation and unbounded long-lag ratio adjustment are not improving overall performance.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date. target=pd.Timestamp(task['target_end_date']); cutoff=min(pd.Timestamp(task['issue_date']), target) if 'issue_date' in task else target. Keep rows with date <= cutoff, sort by date. If n==0, prediction=0. Otherwise last_date,last_val; lag_days=(target-last_date).days. Define closest(d): nearest history date to d within 14 calendar days, tie choose earliest, return admissions or None. If lag_days<=28: prediction=last_val (persistence); if last_val is nonfinite set 0. If lag_days>28: prior_target_val=closest(target-pd.Timedelta(weeks=52)); prior_anchor_val=closest(last_date-pd.Timedelta(weeks=52)); if prior_target_val is not None: if prior_anchor_val is not None and prior_anchor_val>0: ratio=last_val/prior_anchor_val; ratio_pred=prior_target_val*ratio; prediction=0.5*prior_target_val+0.5*ratio_pred; else prediction=prior_target_val; else prediction=median of last min(12,n) admissions. If prediction is nonfinite or <0, set 0. Write ./working/prediction.json as {\"prediction\": prediction}.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "lag=203 enters long branch; 52-week prior target=2023-11-18 (373), ratio=2024-04-27/2023-04-29=150/110=1.3636, ratio_pred about 508.6, prediction=0.5*373+0.5*508.6, about 440.8."
      }
    }
  ]
}