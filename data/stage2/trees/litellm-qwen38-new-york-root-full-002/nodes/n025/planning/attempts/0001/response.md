{
  "directions": [
    {
      "title": "Restore persistence/annual-analogue lag switch",
      "hypothesis": "Short-lag origins (28 of 35) have a 14-day lead, so the latest observation best captures the current seasonal state. Averaging the last 3 observations damps a recent rise, as seen in short_lag where 2024-11-09 is 55 while the last-3 mean is 22.33. Restoring persistence for lag<=60 and a nearest same-week-last-year analogue for lag>60 should recover the n004-level MAE near 350.",
      "rationale": "Ancestor n004 had MAE 349.74, lower than selected parent n025 MAE 506.10, and the supplied short_lag case shows a sharp recent increase from 15 on 2024-11-02 to 55 on 2024-11-09 that the parent's last-3 mean attenuates.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, write 0.0. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 60: forecast = admissions of the last row. If lag_days > 60: analogue_date = target_end_date - 364 days. Use the admissions value exactly at analogue_date if present; otherwise the closest observation within 28 days of analogue_date; otherwise the median of observations in target_end_date month in the previous year; otherwise the median of observations in that calendar month in any year; otherwise the median of all observations. Clamp to max(0.0, forecast); if not finite use 0.0; write {'prediction': forecast} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "lag_days = 14, so the short-lag branch is taken and the prediction equals the 2024-11-09 admissions value, 55."
      }
    },
    {
      "title": "Long-lag analogue scaled by recent year-over-year ratio",
      "hypothesis": "For long-lag origins (161-203 days), the latest available rows are spring or early summer and the target is late fall/winter. The parent's raw previous-year window ignores current-year seasonal intensity. Scaling the previous-year target analogue by the ratio of the latest observation to the prior-year same-date observation should improve the 7 long-lag origins when the current year season is stronger or weaker, while short-lag remains persistence.",
      "rationale": "In long_lag, the target analogue 2023-11-18 is 123, the latest observation 2024-04-27 is 163, and the prior-year same date 2023-04-29 is 37; the year-over-year ratio is about 4.41, so a scaled forecast is about 542 rather than the unscaled 123.",
      "implementation_instructions": "Read task and history; sort by date; empty history writes 0.0. Compute lag_days as target_end_date minus last_observed_date. If lag_days <= 60: forecast = last admissions. If lag_days > 60: target_analogue_date = target_end_date - 364 days. base = exact value at target_analogue_date, else closest within 14 days, else closest within 28 days. current = value at last_observed_date. prev_date = last_observed_date - 364 days; prev = exact value at prev_date, else closest within 14 days. If base, current, and prev are all finite and prev > 0 and current > 0: forecast = base * current / prev. Else if base is finite: forecast = base. Else fallback: closest observation within 28 days of target_analogue_date; then median in target month previous year; then median in target month any year; then median of all observations. Clamp to max(0.0, forecast); if not finite use 0.0; write {'prediction': forecast}.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "lag_days = 203, so the long-lag branch is taken; base=123, current=163, prev=37, therefore prediction = 123 * 163 / 37, approximately 541.86."
      }
    }
  ]
}