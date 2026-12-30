{
  "directions": [
    {
      "title": "Seasonally scaled short-lag momentum",
      "hypothesis": "For 14-day lag origins, the forecast horizon is two weeks beyond the last released week. The previous year's two-week growth from the week matching the last observation to the week matching the target is a strong seasonal signal when recent admissions are low and ramping. Blending it with parent one-step momentum should reduce short-lag MAE while preserving the parent long-lag behavior.",
      "rationale": "In the supplied short_lag case, 2024-11-09=34 after 2024-11-02=27 gives parent momentum 36.1 for target 2024-11-23. The supplied prior-year rows 2023-11-11=54 and 2023-11-25=102 show about 1.89x growth over the same interval, so one-step persistence may understate the target.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If n_rows==0 predict 0. Compute last_obs_date and lag_days=(target_end_date-last_obs_date).days. If lag_days<=28: parent_short=last+0.3*(last-prev) if n_rows>=2 else last. Use 364-day week-year alignment: d_last=last_obs_date-364d, d_target=target_end_date-364d. Select the closest observation to d_last within 10 days and the closest observation to d_target within 10 days by calendar date, never by row offset. If either is missing or the d_last value is <=0, fallback to parent_short. Otherwise growth=clip(prior_target_value/prior_last_value,0.5,2.0), scaled=last_value*growth, prediction=0.5*parent_short+0.5*scaled. If lag_days>28, use the supplied parent long-lag logic unchanged. Finally enforce finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Short-lag branch with lag=14; prior_last=54 on 2023-11-11 and prior_target=102 on 2023-11-25 give growth 1.889, so prediction is greater than 36.1 and less than 102."
      }
    },
    {
      "title": "Calendar long-lag anchor with spring level adjustment",
      "hypothesis": "For long-lag origins, the nearest previous 52-week observation to target_end_date captures seasonal timing but ignores the current year's observed spring level. Multiplying the anchor by a shrunk ratio of the latest available observation to its prior 52-week counterpart should improve the seven long-lag origins when the current season is stronger or weaker, while calendar 364-day alignment prevents repeated forecasts from index-based lags.",
      "rationale": "In the supplied long_lag case, target 2024-11-16 aligns exactly to 2023-11-18=72 by 364-day alignment, but the current late-spring observation 2024-04-27=86 is far above its prior-year counterpart 2023-04-29=19, indicating that the unscaled seasonal anchor 72 may understate the current-year target.",
      "implementation_instructions": "Read inputs and sort by date. If n_rows==0 predict 0. Compute lag_days. If lag_days<=28, use the supplied parent short-lag momentum unchanged. If lag_days>28 and n_rows<53, use the parent month-median fallback. Else target_prior=target_end_date-364d. If an observation is within 7 days of target_prior, anchor=that value; otherwise if observations bracket target_prior within 14 days and their day-distance sum > 0, anchor is the day-distance linear interpolation between them; otherwise anchor=median of up-to-three nearest. For level adjustment, current_ref=last observation. Find the closest observation to current_ref.date-364d within 10 days. If found and its value >0, ratio=current_ref.value/prior_ref.value, factor=1+0.3*(ratio-1), factor=clip(factor,0.5,2.0), prediction=anchor*factor. If prior_ref is missing or its value is 0, prediction=anchor. If current_ref.value is 0 and prior_ref>0, ratio is 0 and factor is 0.7. Ensure finite nonnegative and write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "Long-lag branch with lag=203; anchor is 72 from 2023-11-18, and the current/prior pair 86/19 gives factor 2.0 after clipping, so prediction is greater than 72."
      }
    }
  ]
}