{
  "directions": [
    {
      "title": "Short-lag multiplicative seasonal-ratio forecast",
      "hypothesis": "At 14-day lags (28 of 35 origins), the target is two weeks after the last released week. Parent persistence uses only the last level and discards the prior-year seasonal slope between the comparable last week and target week. If the current season is a scaled version of the prior season, last_obs * (prior_target / prior_last) uses both current level and seasonal slope, and should reduce MAE when both prior-year anchors exist and prior_last is nonzero; otherwise it falls back to parent persistence.",
      "rationale": "short_lag supplies 2024-11-09=55, 2023-11-11=88, and 2023-11-25=178; the parent's lag<=21 branch would output 55 and ignore the prior-year 88 to 178 progression.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date; keep rows with date <= issue_date. Let last_date=max(date), lag=(target_end_date-last_date).days. If lag <= 21: last=admissions at last_date. Find p_target as the admissions value closest to target_end_date - 364 days with abs date diff <= 7 days; find p_last closest to last_date - 364 days within 7 days. If last > 0, p_last > 0, and p_target is found: factor = min(4.0, max(0.25, p_target / p_last)); prediction = last * factor. Else prediction = last. If lag > 21: use the parent long branch: prediction = closest value to target_end_date - 364 days within 7 days, else median(admissions); if history is empty prediction=0. Clamp prediction to max(0.0, prediction) and replace nonfinite values with 0. Write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "lag=14 enters the short seasonal-ratio branch; last=55, p_last=88, p_target=178, so prediction=55*(178/88)=111.25."
      }
    },
    {
      "title": "Long-lag damped current-to-prior-year ratio correction",
      "hypothesis": "Parent uses a prior-year same-week analogue for lags > 21 days, which is appropriate for the seven long-lag origins, but it discards current-season intensity visible in the latest stale observation. If the latest observation is systematically above or below its prior-year same week, a damped ratio correction to the prior-year target should improve those origins; square-root damping and clipping limit damage from the 161-203 day gap and noisy ratios.",
      "rationale": "long_lag supplies 2024-04-27=163, 2023-04-29=37, and target analogue 2023-11-18=123; the parent's lag>21 branch would output 123 and ignore the 163/37 current-season intensity signal.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date; keep rows with date <= issue_date. Let last_date=max(date), last=admissions at last_date, lag=(target_end_date-last_date).days. If lag <= 21: prediction=last, preserving the parent short-lag branch. If lag > 21: find p_target closest to target_end_date - 364 days within 7 days. If p_target is missing, prediction=median(admissions), or 0 if empty. Else find p_last closest to last_date - 364 days within 7 days. If last > 0, p_last > 0, and p_last is found: factor = sqrt(last / p_last); factor = min(4.0, max(0.25, factor)); prediction = p_target * factor. Else prediction = p_target. Clamp prediction to max(0.0, prediction) and replace nonfinite values with 0. Write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "lag=203 enters the long damped-ratio branch; last=163, p_last=37, p_target=123, so prediction=123*sqrt(163/37) approx 258.2."
      }
    }
  ]
}