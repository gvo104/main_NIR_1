{
  "directions": [
    {
      "title": "Single recent YoY ratio short-lag",
      "hypothesis": "The most recent week's year-over-year ratio captures current-season intensity better than averaging three recent weeks when h<=4, especially after a visible jump; expected to reduce MAE on the 28 short-lag origins while preserving the long-lag annual analogue path.",
      "rationale": "Ancestor n018's single-ratio MAE 334.04 is lower than selected parent n038's multi-ratio MAE 397.83, suggesting the added 3-week ratio averaging is overall harmful.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv, parse dates, sort by date, and keep only rows with date <= issue_date. If empty, write 0.0. Let last_date and last_value be the final row. h = max(1, round((target_end_date - last_date).days / 7)). If h <= 4: scan rows from the end backwards; for the first row whose date - 364 days has a history observation within 28 days with prior_value > 0, set ratio = row_value / prior_value. Then target_analogue = target_end_date - 364 days. If a history observation is within 28 days of target_analogue, forecast = ratio * analogue_value; otherwise forecast = last_value. If no valid ratio is found, forecast = last_value. If h > 4: use the nearest history observation to target_end_date - 364 days within 28 days; if none exists, forecast = median(admissions), or 0.0 if empty. Clip to 0.0 and write ./working/prediction.json deterministically.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "h=2; nearest prior for 2024-11-09 is 2023-11-11, giving 55/88=0.625, and target analogue is 2023-11-25=178, so prediction is 111.25."
      }
    },
    {
      "title": "Bounded cross-season ratio long-lag",
      "hypothesis": "For h>4, the parent discards the current-season level in the last released observation; scaling the prior-year target by a bounded last-observation-to-52-week-prior ratio can capture a real year-to-year intensity shift, with the cap limiting extrapolation when that same-season signal is unreliable.",
      "rationale": "long_lag shows a visible current-versus-prior spring level shift: 2024-04-27=163 versus supplied calendar row 2023-04-29=37, while the selected parent's long-lag branch only uses the prior-year target.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv, parse dates, sort by date, and keep rows with date <= issue_date. If empty, write 0.0. last_date/last_value are the final row. h = max(1, round((target_end_date - last_date).days / 7)). Define nearest(date) as the value of the closest history row within 28 days, else None. If h <= 4: scan rows from the end backwards; for the first row with nearest(row.date - 364 days) not None and > 0, set ratio = row_value / prior_value. Let target_prior = nearest(target_end_date - 364 days). If both ratio and target_prior exist, forecast = ratio * target_prior; otherwise forecast = last_value. If h > 4: target_prior = nearest(target_end_date - 364 days) and last_prior = nearest(last_date - 364 days). If target_prior, last_prior, and last_prior > 0 all exist, set ratio = min(max(last_value / last_prior, 0.5), 2.0) and forecast = target_prior * ratio. Else if target_prior exists, forecast = target_prior. Else forecast = median(admissions), or 0.0 if empty. Clip to 0.0 and write prediction.json deterministically.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "h=29; ratio from 2024-04-27/2023-04-29 is 163/37, clipped to 2.0; target analogue is 2023-11-18=123, so prediction is 246.0."
      }
    }
  ]
}