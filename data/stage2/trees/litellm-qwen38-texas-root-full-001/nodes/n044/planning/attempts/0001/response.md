{
  "directions": [
    {
      "title": "Short-lag lead-week seasonal ratio",
      "hypothesis": "For lag <= 14 days, the latest published observation is a lead week for target_end_date. Multiplying the previous-year target week by current lead week / previous-year lead week uses the prior season's week-by-week shape and the current season's relative intensity. This differs from the parent's additive 0.5 recent-median + 0.5 seasonal-row blend and should reduce MAE on the 28 short-lag origins when the current season is clearly above or below the prior year at the same phase.",
      "rationale": "Fixed short_lag supplies the exact inputs: target 2024-11-23, previous target week 2023-11-25=534, previous lead week 2023-11-11=427, and current lead week 2024-11-09=182. The parent discards 2023-11-11 and uses median(last 4)=79, giving 306.5. Using the prior lead week creates an input-specific ratio branch rather than repeating the n009/n044 seasonal-blend forecast.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and keep rows with date <= issue_date if issue_date exists, otherwise date <= target_end_date. If no rows remain, write 0.0. Compute last_date and lag_days=(target_end_date-last_date).days. Set seasonal_ref=target_end_date-364 days and seasonal_estimate to the admissions value of the single closest row to seasonal_ref, breaking ties by earliest date; if no rows exist use 0.0. If lag_days <= 14: current_lead is the admissions value at last_date; prev_lead_date=seasonal_ref-lag_days days; prev_lead is the closest admissions value to prev_lead_date, earliest date on ties. If current_lead is missing or <= 0, or prev_lead is missing or <= 0, fall back to the parent short-lag blend 0.5*median(last min(4,n) admissions) + 0.5*seasonal_estimate. Otherwise ratio=clip(current_lead/prev_lead, 0.25, 4.0) and prediction=seasonal_estimate*ratio. If lag_days > 14: prediction=seasonal_estimate. Finally coerce to a finite nonnegative number and write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "lag=14 ratio branch active; forecast=534*(182/427)≈227.61, not the parent 306.5."
      }
    },
    {
      "title": "Long-lag spring seasonal-intensity ratio",
      "hypothesis": "For lag > 14 days, the latest observation is far before target, often a spring endpoint while target is fall/winter. Scaling the previous-year target week by current endpoint / previous endpoint at the same calendar position uses year-over-year seasonal intensity information the parent discards. Expected effect: lower MAE on the 7 long-lag origins when the recent season's endpoint is systematically stronger or weaker than the prior year, and predictions vary by input-specific spring ratio rather than repeating the parent's unchanged seasonal lookup.",
      "rationale": "Fixed long_lag shows target 2024-11-16, seasonal row 2023-11-18=373, current endpoint 2024-04-27=150, and previous endpoint 2023-04-29=110. The parent uses only 373; the 150/110≈1.364 ratio is an input-specific seasonal-intensity signal available at the measured long lead time.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and keep rows with date <= issue_date if issue_date exists, otherwise date <= target_end_date. If no rows remain, write 0.0. Compute last_date, lag_days=(target_end_date-last_date).days, seasonal_ref=target_end_date-364 days, and seasonal_estimate as the closest admissions value to seasonal_ref, earliest date on ties, else 0.0. If lag_days > 14: current_anchor is the admissions value at last_date; prev_anchor_date=last_date-364 days; prev_anchor is the closest admissions value to prev_anchor_date, earliest date on ties. If current_anchor is missing or <= 0, or prev_anchor is missing or <= 0, fall back to prediction=seasonal_estimate. Otherwise ratio=clip(current_anchor/prev_anchor, 0.25, 4.0) and prediction=seasonal_estimate*ratio. If lag_days <= 14: retain the parent short-lag blend 0.5*median(last min(4,n) admissions) + 0.5*seasonal_estimate. Finally coerce to a finite nonnegative number and write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "lag=203 ratio branch active; forecast=373*(150/110)≈508.64, not the parent 373."
      }
    }
  ]
}