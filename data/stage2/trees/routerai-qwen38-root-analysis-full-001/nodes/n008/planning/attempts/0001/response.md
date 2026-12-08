{
  "directions": [
    {
      "title": "Ratio-adjusted seasonal naive for 14-day leads",
      "hypothesis": "The ratio of the latest observation to the observation 52 weeks earlier captures a level shift relative to last year; multiplying the 52-week target point by that ratio should improve short-lead forecasts when the current season level differs from the prior year.",
      "rationale": "short_lag has last row 2024-11-09=2516, prior-year same-lead 2023-11-11=2776, and target-52w 2023-11-25=4387; the parent uses 4387 and ignores the 2516/2776 level ratio.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date. Sort by date. If empty, write prediction 0. Let last_date and last_val. Compute lag_days = (target_end_date - last_date).days; if not finite or negative, use task.get('target_lag_days', 14). If lag_days <= 28: t52 = target_end_date - 364 days; l52 = last_date - 364 days. Find nearest rows within 14 days using pandas DatetimeIndex.get_indexer method='nearest'; accept only if abs(date difference) <= 14 days. Let y52 and ylead be values or None. If y52 and ylead exist and ylead > 0: scale = clip(last_val / ylead, 0.5, 2.0); pred = y52 * scale. Else pred = last_val. If lag_days > 28: pred = last_val. If pred is nonfinite or negative, set pred = 0. Write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Short-lead ratio branch is taken because 2776 > 0 and scale = 2516/2776 is within [0.5, 2.0]; prediction = 4387 * 2516 / 2776 = 3976.1."
      }
    },
    {
      "title": "Lag-decayed persistence and seasonal blend",
      "hypothesis": "A 52-week seasonal point becomes less reliable as the calendar gap from the last observation grows; blending it toward persistence with weight 14/(14+lag) should reduce MAE, especially for the seven long-lag origins, while retaining some seasonal signal for short leads.",
      "rationale": "Ancestor persistence MAE 6333 beats selected parent MAE 9214; long_lag has target_lag_days=203, last 2024-04-27=2337 and 52-week 2023-11-18=3422, so a long-lag shrinkage toward persistence is supported.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date. Sort by date. If empty, write prediction 0. Let last_date and last_val. Compute t52 = target_end_date - 364 days. Find nearest row within 14 days using pandas DatetimeIndex.get_indexer method='nearest'; if missing, set y52 = last_val. Compute lag_days = (target_end_date - last_date).days; if not finite or negative, use task.get('target_lag_days', 14); set lag_days = max(0, lag_days). weight = 14 / (14 + lag_days). pred = (1 - weight) * last_val + weight * y52. If pred is nonfinite or negative, set pred = 0. Write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "lag_days = 203 gives weight = 14/217 = 2/31; prediction = (29/31) * 2337 + (2/31) * 3422 = 2407.0."
      }
    }
  ]
}