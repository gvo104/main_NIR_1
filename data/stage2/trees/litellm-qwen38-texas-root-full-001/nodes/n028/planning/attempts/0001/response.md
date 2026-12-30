{
  "directions": [
    {
      "title": "Long-lag 52-week seasonal ratio",
      "hypothesis": "For the 7 long-lag origins, the parent's same-week-last-year value can be wrong when the current season is above or below the prior season at the last published week. Scaling the prior-year target week by last_value divided by its prior-year same week should reduce MAE on those origins and avoid repeated seasonal-persistence outputs.",
      "rationale": "The fixed long_lag input contains 2024-04-27=150, 2023-04-29=110, and 2023-11-18=373, so the current last-published spring level is about 1.36 times the prior-year spring level while the parent would only use 373.",
      "implementation_instructions": "Modify only the parent's long-lag branch. Read task.json and history.csv; sort by date and keep only date <= issue_date; if empty predict 0. Let last_date and last_val be the final row. If (target_end_date - last_date).days <= 28, keep parent persistence. Otherwise compute target_seasonal = target_end_date - 364 days and base_seasonal = last_date - 364 days. For each, choose the history date closest to that seasonal date within 7 days; if tied, choose the later date. If target seasonal is missing, use last_val. If base seasonal is missing or base_value <= 0, use target seasonal if valid, otherwise last_val. If both are valid, prediction = max(0, last_val * target_seasonal_value / base_value). Replace nonfinite or negative values with 0 and write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "Lag 203 enters the long branch; closest target seasonal is 2023-11-18=373 and closest base seasonal is 2023-04-29=110, so prediction is 150*373/110 = 508.636..., not 373."
      }
    },
    {
      "title": "Short-lag backtested 364-day blend",
      "hypothesis": "For 14-day short-lag origins, the parent discards the previous-year target week. A convex blend of the last published value and the closest 364-day-earlier target week, with the weight chosen by 14-day-ahead backtesting on released history, should improve MAE when the seasonal week carries information and otherwise fall back to persistence, while producing origin-specific forecasts instead of repeated persistence.",
      "rationale": "The fixed short_lag input has both 2024-11-09=182 and 2023-11-25=534 available at issue_date, so a 364-day target-week signal is present but unused by the parent's last-observation rule.",
      "implementation_instructions": "Modify only the parent's short-lag branch. Filter history to date <= issue_date; if empty predict 0. If (target_end_date - last_date).days > 28, keep the parent long-lag branch. For short-lag, set p = last_val and s = admissions closest to target_end_date - 364 days within 7 days, choosing the later date if tied. If s is missing, prediction = p. To choose alpha in [0,1] deterministically, build a training set from history rows d where d+14 days is a row date, d+14 <= issue_date, and a seasonal value for d+14 (closest to d+14-364 within 7 days) exists. For each such d, y = admissions[d+14], x_p = admissions[d], x_s = seasonal value. Grid-search alpha in {0, 0.05, ..., 1.0} minimizing mean absolute error of alpha*x_p + (1-alpha)*x_s; on ties choose alpha=1. If fewer than 10 valid training pairs, set alpha=1. Prediction = max(0, alpha*p + (1-alpha)*s). If nonfinite, predict 0 and write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "Lag 14 enters the short branch; p=182 from 2024-11-09 and s=534 from 2023-11-25, so the output is a finite convex blend in [182, 534]."
      }
    }
  ]
}