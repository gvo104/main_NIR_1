{
  "directions": [
    {
      "title": "Prior-year growth scaling for short lags",
      "hypothesis": "For gap_days <= 21, the prior-year change from the week matching the latest observation to the target week can capture seasonal ramp. Scaling the current last observation by that prior-year ratio and blending with the prior-year target should reduce MAE on the 28 short-lag origins, especially when current admissions are below the prior-year target and the prior-year ratio is far from 1; it equals the parent blend when the ratio is 1.",
      "rationale": "In short_lag, the latest row is 2024-11-09,55 after 2024-11-02,15, while calendar rows show 2023-11-11,88 and 2023-11-25,178, so the prior-year corresponding week roughly doubled before the target week. The parent discards the prior-year base week and uses a fixed 50/50 blend of last observation and target prior.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, write 0. Compute last_date, gap_days=(target_end_date-last_date).days. If gap_days>21, retain parent medium/long logic unchanged. If gap_days<=21: last=last admissions. target_value=admissions at row closest to target_end_date-364d within 21d, ties earlier; base_value=admissions at row closest to last_date-364d within 21d, ties earlier. If target_value is None, forecast=last. Else if base_value is None or base_value<=0, forecast=0.5*last+0.5*target_value. Else ratio=target_value/base_value; bounded=clip(ratio,0.5,3.0); forecast=0.5*(last*bounded)+0.5*target_value. Force finite and nonnegative, using last if NaN then 0. Write ./working/prediction.json as JSON with key prediction and value forecast. No fitting is used, so execution is deterministic and linear in history length.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "short-lag branch: last=55 on 2024-11-09, target_value=178 on 2023-11-25, base_value=88 on 2023-11-11; prediction=0.5*(55*178/88)+0.5*178=144.625."
      }
    },
    {
      "title": "Off-season reset for long lags",
      "hypothesis": "When gap_days > 120, the latest observations are from a completed seasonal episode and the parent's 30% recent-mean component can overstate a mid-winter target. Replacing that recent mean with the prior-year value at the same last-observation week should reduce MAE on the 7 long-lag origins by anchoring the forecast to the seasonal reset between end-of-season and the target week.",
      "rationale": "In long_lag, the last recent rows are spring 2024 peak values ending 2024-04-27,163, but target_end_date is 203 days later (2024-11-16); calendar rows show 2023-11-18,123 for the prior-year target week and 2023-04-29,37 for the prior-year end-of-season week, a reset the parent's recent mean ignores.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, write 0. Compute last_date, gap_days=(target_end_date-last_date).days. If gap_days<=120, retain parent logic unchanged. If gap_days>120: target_value=admissions at row closest to target_end_date-364d within 21d, ties earlier; base_value=admissions at row closest to last_date-364d within 21d, ties earlier. If target_value is not None: if base_value is not None, forecast=0.85*target_value+0.15*base_value; else forecast=0.95*target_value+0.05*last. If target_value is None, use parent long fallback: forecast=admissions at closest overall row to target_end_date-364d if available, else mean of last up to 3 admissions. Force finite and nonnegative, using target_value if NaN then 0. Write ./working/prediction.json as JSON with key prediction and value forecast. No fitting is used, so execution is deterministic and linear in history length.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap=203 triggers off-season reset; target_value=123 on 2023-11-18, base_value=37 on 2023-04-29; prediction=0.85*123+0.15*37=110.1."
      }
    }
  ]
}