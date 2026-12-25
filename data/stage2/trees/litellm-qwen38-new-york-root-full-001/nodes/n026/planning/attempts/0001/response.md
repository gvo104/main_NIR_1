{
  "directions": [
    {
      "title": "Short-lag seasonal proportionality",
      "hypothesis": "At the 28 short-lag origins, the 14-day gap may move admissions away from the last released week. Scaling the closest prior-year target value by the current week's ratio to its prior-year same-week value uses seasonal shape and current intensity, should reduce MAE when the current season is not on last year's exact scale, and produces origin-specific forecasts rather than repeated pure persistence.",
      "rationale": "The parent short branch discards prior-year two-week shape and uses only the last value. The fixed short_lag case supplies the required released rows: last 2024-11-09=55, closest prior-year same-week 2023-11-11=88, and target-364 2023-11-25=178. Ancestor n005's absolute last-value blend was worse than n001, so this uses a relative YoY shape ratio instead of adding last-level directly.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date. If history is empty, write 0. Set target_end_date, last_date, last_val, and gap_days = target_end_date - last_date. For gap_days <= 28: find the closest history date to target_end_date - 364 days (T) and to last_date - 364 days (C); if equidistant choose the earlier date. If T exists and C value is finite and C > 0, ratio = T / C, clamp ratio to [0.25, 4.0], prediction = last_val * ratio. If C is missing, zero, or nonfinite, fallback prediction = last_val. For gap_days > 28, retain the parent long branch: prediction is the admissions value closest to target_end_date - 364 days, with fallback to last_val if no such observation exists. Clamp to max(0.0, prediction) and write finite JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "short branch (gap 14); with T=178 and C=88, ratio=178/88, prediction=55*178/88=111.25."
      }
    },
    {
      "title": "Long-lag intensity-scaled seasonal anchor",
      "hypothesis": "For the 161-203 day origins, the single prior-year target week is a stable anchor but can repeat across nearby origins and ignores whether the latest released season endpoint was stronger or weaker than its prior-year counterpart. Multiplying the anchor by a damped same-date ratio from the latest released observation to its prior-year counterpart makes long-lag forecasts origin-specific and may reduce MAE when season intensity shifts.",
      "rationale": "The parent long branch uses only the closest target-364 value. The fixed long_lag case shows the ignored signal: latest released 2024-04-27=163, closest prior-year counterpart 2023-04-29=37, and seasonal anchor 2023-11-18=123. Ancestor n005's absolute geometric mean of anchor and last value was worse, so this direction uses a relative same-date intensity ratio with damping instead of the last level directly.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date. If history is empty, write 0. Set last_date, last_val, and gap_days. For gap_days <= 28, prediction = last_val. For gap_days > 28: S is the admissions value closest to target_end_date - 364 days; if S is missing, fallback prediction = last_val. P is the admissions value closest to last_date - 364 days; if equidistant choose the earlier date. If P is missing, zero, or nonfinite, fallback prediction = S. Otherwise ratio = last_val / P, clamp ratio to [0.25, 4.0], scale = sqrt(ratio), and prediction = S * scale. Clamp to max(0.0, prediction) and write finite JSON.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "long branch (gap 203); ratio=min(4,163/37)=4, scale=sqrt(4)=2, prediction=123*2=246.0."
      }
    }
  ]
}