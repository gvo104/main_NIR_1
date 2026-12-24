{
  "directions": [
    {
      "title": "Seasonal-ratio short-lag forecast",
      "hypothesis": "For 14-day origins, prior-year target and prior-year same last-observation dates give seasonal shape. Scaling the prior-year target by current last / prior last ratio uses current season intensity. Expected effect: better than the repeated damped-OLS trend when the local 6-week slope misses seasonal acceleration, especially when both 364-day anchors exist within 14 days.",
      "rationale": "short_lag releases 2023-11-25=459 (target-364) and 2023-11-11=231 (last-364) while current last 2024-11-09 is 142; the parent gap<=28 branch discards these annual anchors.",
      "implementation_instructions": "Read history.csv and task.json; sort by date. Compute last_date, target_end_date, gap_days. If gap_days<=28: find A_target as admissions at the nearest date to target_end_date-364 within 14 days; find A_last as admissions at the nearest date to last_date-364 within 14 days. If A_target exists and A_last>0, forecast = A_target * clip(last_admissions / A_last, 0.5, 2.0). If A_target exists but A_last is missing or <=0, forecast = A_target. If A_target is missing, fall back to the parent damped OLS trend on the last 6 weeks (x=0..5, phi=0.7, h=gap_days/7); if fewer than 3 rows, use the last observation or 0. If gap_days>28, keep the parent fallback: nearest target-364 within 14 days, else mean of last 4. Clip to nonnegative, replace nonfinite with 0, and write the required prediction JSON. No training.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2023-11-25",
          "2023-11-11",
          "2024-11-09"
        ],
        "expected": "Uses seasonal-ratio branch; A_target=459, A_last=231, last=142, ratio=142/231 unclipped, prediction=459*142/231 about 282.15, finite nonnegative."
      }
    },
    {
      "title": "Capped-ratio long-lag seasonal fallback",
      "hypothesis": "For the 7 origins with gap>28, a single prior-year target can misstate season intensity. Scaling it by a capped current/prior same-period index and blending 50/50 with the unadjusted anchor preserves seasonality while limiting variance. Expected to improve long-lag MAE when current released levels indicate a different season intensity, changing the repeated single-annual-analogue fallback.",
      "rationale": "long_lag releases 2023-11-18=360 (target-364), 2023-04-29=26 (last-364), and current last 2024-04-27=151; the parent fallback uses only 360 and ignores this released relative-level signal.",
      "implementation_instructions": "Read history.csv and task.json; sort by date. Compute last_date, target_end_date, gap_days. If gap_days>28: find A as admissions at the nearest date to target_end_date-364 within 14 days; find D as admissions at the nearest date to last_date-364 within 14 days. If A exists and D>0, index = clip(last_admissions / D, 0.5, 2.0), forecast = 0.5*A + 0.5*A*index. If A exists but D is missing or <=0, forecast = A. If A is missing, use the parent fallback mean of the last 4 observations, or 0 if no observations. If gap_days<=28, keep the parent damped OLS trend on the last 6 weeks with phi=0.7, using the last observation if fewer than 3 rows. Clip to nonnegative, replace nonfinite with 0, and write the required prediction JSON. No training and no zero-denominator division.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2023-04-29",
          "2024-04-27"
        ],
        "expected": "Uses long-lag capped-ratio branch; A=360, D=26, last=151, index=clip(151/26,0.5,2)=2, prediction=0.5*360+0.5*360*2=540, finite nonnegative."
      }
    }
  ]
}