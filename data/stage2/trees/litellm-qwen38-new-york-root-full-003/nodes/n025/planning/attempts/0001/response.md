{
  "directions": [
    {
      "title": "Recency-weighted short-lag persistence",
      "hypothesis": "When lag_days <= 28, the latest week contains more information than the parent's equal three-week mean; the persistence ancestor's lower MAE suggests recency is underweighted. Weighting the last, second-last, and third-last weeks more heavily should reduce MAE on the lag-14 origins and reduce repeated forecasts by making each origin depend on its latest observation.",
      "rationale": "short_lag recent rows show 2024-10-26=7, 2024-11-02=15, and 2024-11-09=55, so the parent's equal mean is 25.667 while the latest week is 55.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. If history is empty, write 0. Sort by date. Compute lag_days = (target_end_date - max(date)).days. If lag_days <= 28: take the last up to 3 rows in chronological order and forecast the weighted mean using weights [0.6, 0.3, 0.1] for last, second-last, third-last; if only 2 rows use [0.7, 0.3]; if only 1 row use that value. If lag_days > 28, keep the parent's long branch: admissions of the row closest to target_end_date - 364 days. Replace nonfinite values with 0 and clip to 0. This is deterministic and O(n).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "lag_days=14 selects the short branch; forecast = 0.6*55 + 0.3*15 + 0.1*7 = 38.2, not the parent mean 25.667."
      }
    },
    {
      "title": "Long-lag amplitude-trend calibrated annual analogue",
      "hypothesis": "For lag_days > 28, the parent's single same-week-last-year analogue discards the year-over-year change in seasonal amplitude visible in the most recently completed season. Scaling the annual base by a capped ratio of the latest observation to the same calendar week one year earlier should improve the 7 long-lag origins and make forecasts vary with both target date and recent season intensity.",
      "rationale": "long_lag shows 2023-11-18=123 as the direct annual reference, while 2024-04-27=163 is much larger than 2023-04-29=37, providing an unused positive amplitude-trend signal for the 2024-25 target.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. If empty, write 0. Sort by date. Compute lag_days = (target_end_date - max(date)).days. If lag_days <= 28, keep the parent short branch: mean of last up to 3 rows. If lag_days > 28: base = admissions of the row closest to target_end_date - 364 days. Let d = max(date). recent = admissions at d. prior_date = d - 364 days; prior = admissions of the row closest to prior_date. If prior > 0 and recent is finite, ratio = recent / prior; otherwise ratio = 1. Clip ratio to [0.5, 1.5]. Forecast = base * ratio. If base is missing or nonfinite, fallback to the median of rows within 14 days of target_end_date - 364 days, else 0. Clip to 0 and replace nonfinite with 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "lag_days=203 selects the long branch; base=123, raw ratio=163/37>1.5, capped ratio=1.5, forecast=184.5, not the parent's unadjusted 123."
      }
    }
  ]
}