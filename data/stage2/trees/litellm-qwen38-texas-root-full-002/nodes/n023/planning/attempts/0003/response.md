{
  "directions": [
    {
      "title": "Short-lag ratio clipping",
      "hypothesis": "Extreme low current/prior-year ratios in the short-lag branch often come from a single noisy week or a late seasonal start; clipping the ratio to [0.5, 2.0] should reduce underforecasting when the current season is rising, while leaving moderate ratios unchanged.",
      "rationale": "In the supplied short_lag case, last date 2024-11-09=182, prior-year last anchor 2023-11-11=427, and prior-year target 2023-11-25=534, so the unclipped ratio is 0.426 even though recent weeks rose from 2 to 182.",
      "implementation_instructions": "Patch only the short-lag branch (target_lag_days <= 28) of the parent program. Read ./input/task.json and ./input/history.csv; parse dates, sort by date, and keep rows with date <= min(issue_date, target_end_date) when issue_date is present. If no rows remain, write prediction 0. Keep the parent 7-day nearest-date lookup. For short-lag, compute py_last from last_date - 365 days and py_target from target_end_date - 365 days. If both exist and py_last > 0 and last_value > 0, compute ratio = last_value / py_last, clip ratio to [0.5, 2.0], and set prediction = py_target * ratio. If either prior-year value is missing, py_last == 0, or last_value == 0, fallback to prediction = last_value. Finally clip to nonnegative and write ./working/prediction.json as {\"prediction\": number}. Deterministic, standard I/O only.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short_lag enters the short-lag branch, ratio 182/427=0.426 is clipped to 0.5, so prediction is 534*0.5=267.0."
      }
    },
    {
      "title": "Long-lag ratio shrinkage",
      "hypothesis": "For very long lags, the last available observation may not be from the target season, so full current/prior-year ratio scaling can overstate the target; shrinking the long-lag ratio 50% toward 1 should reduce overforecasting on the 7 long-lag origins while preserving relative-season signal.",
      "rationale": "The supplied long_lag case has last observation 2024-04-27=150, prior-year last anchor 2023-04-29=110, and prior-year target 2023-11-18=373; full parent scaling gives about 508.6, while ancestor n010's prior-year long-lag approach had lower aggregate MAE (339.18 vs 358.08).",
      "implementation_instructions": "Patch only the long-lag branch (target_lag_days > 28) of the parent program. Use the same deterministic input loading and 7-day nearest-date lookup. If no rows remain, write prediction 0. For long-lag, find py_target at target_end_date - 365 days and py_last at last_date - 365 days. If py_target is missing, fallback to the median of the last min(12, len(df)) admissions. If py_target exists but py_last is missing or py_last == 0, prediction = py_target. If py_target exists, py_last > 0, and last_value > 0, compute ratio = last_value / py_last, clip ratio to [0.5, 2.0], and set prediction = py_target * (1 + ratio) / 2. If last_value == 0, use prediction = py_target to avoid forcing a zero seasonal level. Clip to nonnegative and write ./working/prediction.json. Preserve the parent interface and intended scaled-prior-year method.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "long_lag enters the long-lag branch, ratio 150/110=1.3636 is inside the clip band, and 50/50 shrinkage outputs 373*(1+150/110)/2, approx. 440.8."
      }
    }
  ]
}