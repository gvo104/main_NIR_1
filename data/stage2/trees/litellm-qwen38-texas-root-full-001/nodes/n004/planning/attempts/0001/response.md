{
  "directions": [
    {
      "title": "Prior-year ratio seasonal scale",
      "hypothesis": "Flu admissions follow an annual path. The prior-year ratio from the latest week to the target week estimates the seasonal step while respecting the better last-observation signal over multi-week averages. It should reduce MAE when the target week differs from the latest week, especially the 28 short-lag origins, and it makes predictions vary with target_end_date rather than repeat the latest value.",
      "rationale": "short_lag releases 2024-11-09=182, 2023-11-11=427, and 2023-11-25=534, a released seasonal progression that parent's last-observation rule discards.",
      "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date and ./input/history.csv; sort by date and keep only date <= issue_date. Compute T as the nearest kept row to target_end_date shifted one year back, using windows of 7, 14, and 21 days, ties later date. Let d0/v0 be the latest non-missing row. If d0 is missing, predict T if finite else 0. Otherwise compute L as the nearest kept row to d0 shifted one year back using the same windows. If v0 is finite, T and L exist, and L > 0, set r=T/L, truncate r to [0.25, 4], and predict max(0, v0*r). Else predict T if finite, else v0 if finite, else 0. If the result is not finite, use 0. Write a finite nonnegative number to ./working/prediction.json under key prediction. Deterministic, pandas/standard library only.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "Branch: latest 2024-11-09=182, prior-year target 2023-11-25=534, prior-year latest 2023-11-11=427; prediction = 182*534/427 = 227.6066."
      }
    },
    {
      "title": "Lag-gated prior-year target anchor",
      "hypothesis": "The seven long-lag origins can share a stale spring latest observation while their target weeks move from early October to mid-November, so persistence can repeat the same prediction. A prior-year target anchor uses the released seasonal level at each target week and should reduce MAE on the 161-203 day lag origins while preserving short-lag behavior when lag is 21 days or less.",
      "rationale": "long_lag releases 2024-04-27=150, target 2024-11-16, and prior-year target 2023-11-18=373, showing a stale latest observation and a released target-week anchor.",
      "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date and ./input/history.csv; sort by date and keep only date <= issue_date. Let d0/v0 be the latest non-missing row. If d0 is missing, go directly to the anchor step. Compute lag=(target_end_date-d0).days. If lag <= 21, predict max(0, v0). Else anchor step: shift target_end_date back one year and choose the nearest kept row within 7 days, expanding to 14 then 21 days, ties later date. If found, predict max(0, its admissions). Else repeat with two-year shift; else use the median of kept rows within 7 days of the one-year target anchor; else v0 if finite; else 0. If the result is not finite, use 0. Write a finite nonnegative number to ./working/prediction.json under key prediction. Deterministic, pandas/standard library only.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "Branch: lag from 2024-04-27 to 2024-11-16 is 203 days > 21, so select prior-year target 2023-11-18=373 instead of latest 150; prediction = 373.0."
      }
    }
  ]
}