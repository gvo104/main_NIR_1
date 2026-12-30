{
  "data_analysis": "Observed facts: both released histories show annual flu seasonality: summer lows near 0-100, autumn rises, winter peaks 1500-2200, spring declines. short_lag contains a 2024 late-autumn upturn (2024-10-05=2 to 2024-11-09=182) and its last observation is 14 days before target, so recent level/slope are directly testable. long_lag ends 2024-04-27=150, 203 days before target, so current level is stale; prior-year autumn values (e.g. 2023-11-18=373) are the main calendar evidence. History length 83-138, max gap 7 days, lags vary 14-203 days. The two cases are independent issue dates. Selected mechanisms: recent level, 52-week analogue, recent slope. Hypotheses: short-run persistence helps short_lag; 52-week analogue helps when the prior same date exists; recent slope may overstate short upturns. Must test whether 2024-25 autumn follows 2023-24 shape or momentum.",
  "directions": [
    {
      "title": "Recent Three-Week Average",
      "hypothesis": "Primary signal is short-run level/persistence. When the latest observation is close to target_end_date, the mean of the last three published weekly values approximates the target week; strongest in short_lag.",
      "rationale": "short_lag recent_rows show 2024-10-26=63, 2024-11-02=95, 2024-11-09=182, all published before issue and close to target 2024-11-23.",
      "implementation_instructions": "Read history.csv, sort by date, and use only rows dated on/before issue_date. Compute h=(target_end_date-last_date).days/7 for logging. Forecast = max(0, mean(last 3 admissions)). h does not change the level formula but flags long_lag where h=29 that the mean is a stale baseline. Minimum 3 rows; if fewer, mean all available; if none, 0. For long_lag it uses 2024-04-13=208, 2024-04-20=190, 2024-04-27=150 and gives 182.667 as a level fallback, not a seasonal prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Forecast is (63+95+182)/3 = 113.333; write a finite nonnegative value such as 113.333. This directly tests the mean-last-3 mechanism."
      }
    },
    {
      "title": "52-Week Calendar Analogue",
      "hypothesis": "Primary signal is annual seasonality. When target_end_date has a published value exactly 52 weeks earlier, that value estimates the target, especially in long_lag where current-season data are missing and the prior autumn is the best calendar match.",
      "rationale": "long_lag target 2024-11-16 is 52 weeks after calendar_rows date 2023-11-18 with admissions 373; history ends 2024-04-27, so current level is stale.",
      "implementation_instructions": "No training; lookup only, so information availability is exact and no historical release-date approximation is needed. Compute d0=target_end_date-364 days. If a history row equals d0, forecast=that admissions value. If not, use the row closest to d0 within 14 days. Minimum: one row within 14 days of d0. Fallback: mean last 3 if no such row, else 0. Never use rows after issue_date. For short_lag d0=2023-11-25 gives 534; for long_lag d0=2023-11-18 gives 373.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18"
        ],
        "expected": "Because 2023-11-18 + 364 days = 2024-11-16, the exact analogue branch returns 373. Check that the forecast equals 373, finite nonnegative, and no later 2024 row is used."
      }
    },
    {
      "title": "Two-Point Linear Trend",
      "hypothesis": "Primary signal is recent slope/momentum. If the last two published weeks define a stable weekly change, extrapolate by calendar weeks to target; plausible in short_lag during rapid autumn upturns, less reliable across a seasonal gap.",
      "rationale": "short_lag recent_rows rise from 2024-10-26=63 to 2024-11-09=182 over three weeks, giving a positive slope available before target 2024-11-23.",
      "implementation_instructions": "Let d1,d2 be the last two distinct weekly dates, d2 latest, y1,y2 values. h=(target_end_date-d2).days/7; slope=(y2-y1)/((d2-d1).days/7); forecast=max(0, y2+h*slope). Minimum: two rows at least 7 days apart; otherwise forecast last y, or 0 if none. Do not use future rows. For short_lag d1=2024-10-26, d2=2024-11-09, h=2, slope=119/3=39.667, forecast=261.333. For long_lag d1=2024-04-20=190, d2=2024-04-27=150, h=29, slope=-40, forecast clamps to 0; this branch tests whether a decay trend should beat seasonal analogue.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-09"
        ],
        "expected": "With y1=63, y2=182, h=(2024-11-23-2024-11-09).days/7=2, slope=(182-63)/3=39.667; expected forecast=182+2*39.667=261.333, finite nonnegative."
      }
    }
  ]
}