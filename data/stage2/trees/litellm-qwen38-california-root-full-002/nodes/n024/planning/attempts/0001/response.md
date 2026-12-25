{
  "directions": [
    {
      "title": "Short-lag proportional seasonal acceleration",
      "hypothesis": "For 14-day-lag origins, pure latest-value persistence can repeat forecasts; scaling the latest value by the prior-year ratio from the latest week to the target week uses the discarded seasonal acceleration and should reduce MAE when the current season is moving toward a peak, with fallback to persistence if the prior week is zero or missing.",
      "rationale": "Parent short branch would output only 2024-11-09=142, while the fixed short_lag input also contains 2023-11-11=231 and 2023-11-25=459, showing a prior-year increase from the latest week to the target week.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates; keep rows with date <= issue_date. If history empty, write 0. Compute gap=(target_end_date-latest_date).days. If gap<=14: L=latest admissions, D=latest date. Find A closest to target_end_date-364d within 21d; find P closest to D-364d within 21d. If A and P exist and P>0, r=min(max(A/P,0.25),4.0), forecast=L*r. Else if A exists, forecast=0.75*L+0.25*A; else forecast=L. If gap>14, retain parent long-lag 52-week analogue and median fallback. Clamp finite nonnegative; write prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap<=14 branch; L=142, P=231, A=459, ratio=153/77 within clip, prediction≈282.16."
      }
    },
    {
      "title": "Long-lag additive seasonal increment",
      "hypothesis": "For long-lag origins, a pure 52-week analogue can repeat and ignores the current season's released level; adding the prior-year increment from the same current phase to the target week to the latest available admissions should adapt forecasts when the current season is higher or lower, with fallback to the parent seasonal logic.",
      "rationale": "Fixed long_lag provides latest 2024-04-27=151, prior-year phase 2023-04-29=26, and target analogue 2023-11-18=360, so the current phase differs greatly from the prior phase and is available at issue date.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates; keep rows with date <= issue_date. If history empty, write 0. Compute gap=(target_end_date-latest_date).days. If gap>14: L=latest admissions, D=latest date. Find A closest to target_end_date-364d within 21d; find P closest to D-364d within 21d. If A and P exist, forecast=max(0.0, L+(A-P)). Else if A exists, forecast=A. Else use parent fallback: median of months target_month-1,target_month,target_month+1 if >=2 rows, else overall median, else 0. If gap<=14, retain parent persistence. Clamp finite nonnegative; write prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap>14 branch; L=151, P=26, A=360, prediction=max(0,151+(360-26))=485."
      }
    }
  ]
}