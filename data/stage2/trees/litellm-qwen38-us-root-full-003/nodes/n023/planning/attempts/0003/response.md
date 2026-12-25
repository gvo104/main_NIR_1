{
  "directions": [
    {
      "title": "Trend-dominant short-lag with seasonal fallback",
      "hypothesis": "For the 28 origins with 14-day lags, recent weekly influenza momentum is the dominant one-to-two-week signal. When the last three weeks are monotone and the linear trend moves at least 10% away from the last value, the parent's 50/50 seasonal-ratio blend dilutes the momentum; making the trend primary and retaining the seasonal blend only for flat or unstable trends should lower MAE relative to the parent.",
      "rationale": "Ancestor n010, which used trend extrapolation for short-lag origins, had MAE 6139.39, 455.68 better than selected parent n023 MAE 6595.07; the parent's short-lag change was a 50/50 blend with seasonal ratio.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date; if empty write 0. Compute target_end_date, last_date, lag_days. For lag_days <= 28: persistence=last value. Trend: use last min(4,n) rows; if n<3 trend=persistence, else OLS on day offsets from first window date, extrapolate to target, clip negative to 0; if slope<0 and extrap<window mean use window mean; if nonfinite trend=persistence. Seasonal: annual=closest row to target-364 (ISO-week fallback if <53 rows; else persistence). For last 3 rows, match closest prior-year row with gap 357-371 days and prior value>0; average ratios; if fewer than 2 valid ratios ratio=1; seasonal=ratio*annual, if nonfinite seasonal=persistence. Monotone=last three admissions are nondecreasing or nonincreasing. Strong=abs(trend-persistence) >= 0.10*max(persistence,1) and sign(trend-persistence)==sign(slope). If monotone and strong, forecast=trend; otherwise forecast=0.5*trend+0.5*seasonal. For lag_days >28 retain the parent long-lag persistence-analogue blend unchanged. Final forecast=max(0,forecast), replace nonfinite with persistence. Write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Enters short-lag trend-dominant branch: 2024-10-26=1070, 2024-11-02=1440, 2024-11-09=2516 are monotonically increasing, so trend weight is 1 and forecast is the linear trend extrapolation, finite and nonnegative."
      }
    },
    {
      "title": "Long-lag prior-year target-phase analogue",
      "hypothesis": "For long-lag origins, the last observation can be 5-7 months before target and is from the prior season's tail; it is a poor one-week-ahead level for the next season. A point forecast anchored to the prior-year target-phase value, with persistence removed for lag >=150, should reduce bias on the seven long-lag origins.",
      "rationale": "Fixed long_lag has target_lag_days=203, last released row 2024-04-27=2337 after a spring decline, while the target-phase prior-year row is 2023-11-18=3422; parent still blends persistence at 20% when lag >178.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv as in the parent and compute lag_days from the last observed date to target_end_date. Compute annual as in the parent: closest row to target_end_date-364d; if fewer than 53 rows use the most recent prior-year ISO-week match; fallback to persistence if annual is nonfinite. If lag_days >=150, override the parent long-lag blend and set forecast=annual. For all other lags, keep the parent's selected-branch logic unchanged. If history is empty, prediction=0. If the lag>=150 fallback persistence is used, still ensure finite and nonnegative. Write ./working/prediction.json. No denominator computations are introduced.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "Enters lag>=150 override: 2023-11-18=3422 is selected as prior-year analogue and 2024-04-27=2337 receives zero persistence weight, so prediction is 3422 within 1e-6 and finite nonnegative."
      }
    }
  ]
}