{
  "directions": [
    {
      "title": "Short-lag seasonal-drift persistence",
      "hypothesis": "For gap <=28 origins, adding the prior-year drift from the 52-week-lagged anchor to the 52-week-lagged target to the latest observation should reduce MAE when both prior-year rows exist, because it captures the within-season change over the 14-day horizon that parent persistence discards. It changes the short branch that currently repeats n008.",
      "rationale": "short_lag provides 2024-11-09=347, 2023-11-11=462, and 2023-11-25=701, so the available 52-week drift is 701-462=239 and can be applied to the latest value.",
      "implementation_instructions": "Read task.json and history.csv; sort by date and keep only rows <= issue_date. If history is empty write 0. Let last_date and last_val be the final row and gap=(target_end_date-last_date).days. Define analog(d) as the row nearest to d-364 days within 7 days, tie-break earlier date. If gap >28, keep the parent long-lag month+week-of-month mean and its fallbacks. If gap <=28, set tp=analog(target_end_date) and ap=analog(last_date). If both exist, prediction=last_val+(tp-admissions-ap-admissions); otherwise prediction=last_val. If prediction is nonfinite, use the mean of all admissions when available else 0, then clip negative to 0. No division is used, so no zero-denominator case.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap=14 uses the short branch; analog(target) is 2023-11-25=701 and analog(last_date) is 2023-11-11=462, so prediction=347+(701-462)=586."
      }
    },
    {
      "title": "Long-lag seasonal bridge with current-season offset",
      "hypothesis": "For gap >28 origins, adding the offset between the latest current-season value and its 52-week-lagged counterpart to the prior-year target should reduce MAE when both bridge rows exist, because it uses the current season's level change that the parent's unweighted month+week-of-month average discards. It changes the long branch that currently repeats n008.",
      "rationale": "long_lag provides 2023-11-18=652, 2024-04-27=266, and 2023-04-29=137, giving current-season offset 266-137=129 and a prior-year target available for the November target.",
      "implementation_instructions": "Read task.json and history.csv; sort by date and keep only rows <= issue_date. If empty write 0. Let last_date/last_val be final row and gap=(target_end_date-last_date).days. Define analog(d) as row nearest to d-364 days within 7 days, tie-break earlier date. If gap <=28, keep parent persistence. If gap >28, set tp=analog(target_end_date) and ap=analog(last_date). If both exist, prediction=tp-admissions+(last_val-ap-admissions). Else if tp exists, prediction=tp-admissions. Else use parent month+week-of-month mean for target month and ceil(day/7), falling back to overall mean. If no history, 0. Clip negative to 0 and replace nonfinite with the most specific available fallback. No division is used.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "gap=203 uses the long bridge; analog(target) is 2023-11-18=652 and analog(last_date) is 2023-04-29=137, so prediction=652+(266-137)=781."
      }
    }
  ]
}