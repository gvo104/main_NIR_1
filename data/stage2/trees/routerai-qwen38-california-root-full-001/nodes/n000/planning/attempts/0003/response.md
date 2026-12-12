{
  "data_analysis": "Observed: weekly nonnegative CA flu admissions show strong winter peaks and low spring/summer. Short_lag issue 2024-11-13 has data through 2024-11-09, 14d before target; recent 30,30,70,130,89,142 and prior-year Nov 231,459. Long_lag issue 2024-11-06 has data through 2024-04-27, 203d before target; recent spring 150-181, prior-year Nov 360 and prior spring 26. Observed facts: seasonal gap, two issue dates, lag regimes. Hypotheses: recent momentum helps only when last obs within ~28d; same-season prior-year evidence is more useful for long lag; peak magnitude varies by season so scaling/trend may matter. Need test whether exact week, latest value, or recent trend dominate.",
  "directions": [
    {
      "title": "Same-week prior-year analogue",
      "hypothesis": "Primary signal is the admission count nearest target_end-364 days. Expected effect: high winter forecast when target is Nov/Dec and recent data are old; plausible for long_lag and acceptable short_lag baseline. Assumption: the nearest previous-year week is a representative season.",
      "rationale": "long_lag has 2023-11-18=360 while last 2024-04-27=151, so prior-year November is more relevant to 2024-11-16.",
      "implementation_instructions": "Parse date,admissions and target_end. cand=target_end-364d. If a row exists within 7 days of cand, output that row's admissions; choose closest date, ties later. Minimum: one prior-year week. Fallback: median of rows within 28d of cand, else overall median, else 0. Short_lag maps to 2023-11-25=459; long_lag maps to 2023-11-18=360. No future dates.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18"
        ],
        "expected": "target_end-364=2023-11-18; exact/nearest analogue branch returns 360."
      }
    },
    {
      "title": "Latest observation persistence",
      "hypothesis": "Primary signal is the most recent observed level. Expected effect: short 14d forecast continues latest value; plausible for short_lag. Assumption: the last week is close to target week and no sudden seasonal jump.",
      "rationale": "short_lag recent_rows end at 2024-11-09=142, only 14 days before target 2024-11-23.",
      "implementation_instructions": "Compute lag_days=(target_end-last_date).days. If lag_days<=28 and n>=1, output last admissions. If n=0, output 0. If lag_days>28, spring/summer level is not target season; fallback to nearest prior-year same-week value within 7d, else overall median. Minimum: one observation for short branch.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "lag_days=14<=28; persistence branch returns last value 142."
      }
    },
    {
      "title": "Recent 3-week OLS trend",
      "hypothesis": "Primary signal is the short-term slope from the last three observations. Expected effect: adds a small positive momentum adjustment for short_lag when the recent path is upward. Plausible for short_lag only. Assumption: the last three weekly points estimate near-term trend.",
      "rationale": "short_lag recent_rows 2024-10-26=130, 2024-11-02=89, 2024-11-09=142 have positive OLS slope despite the dip.",
      "implementation_instructions": "If lag_days<=28 and n>=3, take last three rows as x=0,1,2 and fit OLS y=a+b*x. Forecast at x=2+lag_days/7. If n<3, use available mean. If lag_days>28, do not extrapolate across seasonal gap; fallback to nearest prior-year same-week value, else overall median. Minimum: three rows for trend branch.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "y=130,89,142; mean=120.33, Sxy=12, Sxx=2, b=6, a=114.33, x=4; forecast=138.33."
      }
    }
  ]
}