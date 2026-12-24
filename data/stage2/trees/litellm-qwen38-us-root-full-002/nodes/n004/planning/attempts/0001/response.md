{
  "directions": [
    {
      "title": "Short-lag damped trend with seasonal fallback",
      "hypothesis": "When target_end_date is within about three weeks of the latest released observation, recent week-over-week momentum is a stronger current signal than the raw 52-week prior. A damped linear trend to target_end_date should reduce MAE on the 28 fourteen-day origins when the season is rising or falling.",
      "rationale": "The parent 52-week anchor ignores the sharp recent rise in short_lag from 548 on 2024-10-19 to 2516 on 2024-11-09, while ancestor persistence had lower aggregate MAE, 6332.71 versus 9213.83.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates; keep finite rows with date <= issue_date. If empty, prediction=0. Otherwise latest_date=max(date), latest_val=admissions at latest_date, target_lag_days=(target_end_date-latest_date).days. If target_lag_days <= 21: use the last m=min(6,max(3,len(df))) rows; if m<2, prediction=latest_val. Else fit a deterministic least-squares line with x=(date-latest_date).days/7 and y=admissions; prediction=latest_val + 0.5*slope*(target_lag_days/7); if prediction is non-finite, use latest_val. If target_lag_days > 21: use the parent seasonal anchor: exact target_end_date-52w, else nearest date within 7 days, else median in [target_end_date-56w,target_end_date-48w], else latest_val. Clip to >=0 and write finite nonnegative prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "target_lag_days=14 selects the short branch; admissions rose from 1440 on 2024-11-02 to 2516 on 2024-11-09, so the fitted slope is positive and the damped forecast is strictly greater than 2516."
      }
    },
    {
      "title": "Long-lag prior-year trajectory scaled by current same-date level",
      "hypothesis": "For multi-month target lags, the 52-week target week is the correct seasonal phase, but the raw prior-year value discards the observed current-season intensity. Scaling the prior-year target by the latest observation divided by the prior-year same date should improve long-lag MAE when the current season is clearly higher or lower than the prior season at the comparable point.",
      "rationale": "long_lag supplies current spring 2024-04-27=2337, prior-year same date 2023-04-29=909, and prior-year target week 2023-11-18=3422, so the current season is much higher than the prior season at the comparable date.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep finite rows with date <= issue_date. If empty, prediction=0. latest_date=max(date), latest_val. seasonal_val = parent 52-week anchor: exact target_end_date-52w, else nearest within 7 days, else median in [target-56w,target-48w], else latest_val. target_lag_days=(target_end_date-latest_date).days. If target_lag_days > 105: prior_date=latest_date-52w; prior_val=exact or nearest within 7 days. If prior_val is finite and >0, ratio=latest_val/prior_val; otherwise ratio=1. factor=1 + 0.5*min(1,max(-1,ratio-1)); prediction=seasonal_val*factor. If target_lag_days <= 105: prediction=latest_val. If prediction is non-finite, use latest_val if available else 0. Clip to >=0 and write finite nonnegative prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "target_lag_days=203 selects the long branch; seasonal_val is 3422 from 2023-11-18, and 2337 divided by prior same-date 909 gives ratio >1, so the damped factor is >1 and the forecast is strictly greater than 3422."
      }
    }
  ]
}