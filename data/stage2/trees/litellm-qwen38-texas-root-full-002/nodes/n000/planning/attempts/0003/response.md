{
  "data_analysis": "Facts: both histories begin 2022-10, have winter peaks, low summer, weekly regularity. short_lag extends to 2024-11-09 and targets 2024-11-23 (14d), showing a late-2024 rise from 2 to 182. long_lag stops 2024-04-27 and targets 2024-11-16 (203d), so recent level is stale but prior-year Apr/Nov anchors exist. Hypotheses: short lag should exploit current level/trend; long lag should exploit seasonal recurrence scaled by spring level. Assumptions to test: calendar alignment to target_end, nearest prior-year date proxy, trend extrapolation stability, no regime break.",
  "directions": [
    {
      "title": "Recent 3-week level (persistence)",
      "hypothesis": "When target_end is within 28 days of the latest observation, admissions are near the current local level; mean of last 3 weeks tracks recent surge or decline.",
      "rationale": "short_lag recent_rows show 2024-10-26=63, 2024-11-02=95, 2024-11-09=182, so recent level is the most current signal.",
      "implementation_instructions": "Load history.csv, sort by date, use rows with date <= target_end_date. Let last_date be max date and target_lag_days=(target_end_date-last_date).days. If no rows, output 0. If target_lag_days<=28, output mean of last 3 admissions. If target_lag_days>28, fallback to nearest released value to target_end_date-365 within 7 days, tie by earlier date; if none, median of last 12 rows if available else median of all rows. Clip to 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "short_lag branch target_lag_days=14<=28; forecast=(63+95+182)/3=113.33. Output finite nonnegative 113.33, using no dates after 2024-11-09."
      }
    },
    {
      "title": "Recent 6-week linear trend",
      "hypothesis": "In short_lag, admissions may have momentum; a least-squares trend over the last 6 weeks extrapolated to target_end captures acceleration or decay.",
      "rationale": "short_lag recent_rows rise from 2024-10-05=2 to 2024-11-09=182, indicating a trend mechanism is active.",
      "implementation_instructions": "Load/sort rows <= target_end_date. If n<6 or target_lag_days>28, fallback: for short_lag use mean last 3; for long_lag use nearest target_end_date-365 within 7 days, else median last 12/all. For short_lag n>=6: take last 6 rows, t=0..5, fit y=a+bt by least squares. h=max(1, round((target_end_date-last_date).days/7)); forecast=a+b*(5+h). If nonfinite or <0, output max(0,a+b*5); clip to 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-05",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Fit last six short_lag values 2,79,46,63,95,182 at t=0..5: b=41.857, a=-43.476. target_lag_days=14, h=2, t=7; forecast=-43.476+41.857*7=249.52, nonnegative."
      }
    },
    {
      "title": "Prior-year seasonal analogue with latest-level ratio",
      "hypothesis": "For long_lag, current data are far before target; the previous year's same calendar window predicts November, scaled by latest current level relative to previous year's corresponding spring level.",
      "rationale": "long_lag latest 2024-04-27=150, with calendar_rows 2023-11-18=373 and 2023-04-29=110, giving a usable seasonal anchor and scale.",
      "implementation_instructions": "Load/sort rows <= target_end_date. Let last_date be max date. Find target_anchor: nearest row to target_end_date-365 within 7 days; if none try -364/-366. Find recent_anchor: nearest row to last_date-365 within 7 days; if none try -364/-366. If both exist, forecast=target_anchor_value*(latest_admission/recent_anchor_value). If ratio nonfinite or outside [0.1,5], use target_anchor_value. If target_anchor missing, median rows within 28 days of target_end_date-365, else overall median. Clip to 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "target_anchor 2023-11-18=373, recent_anchor 2023-04-29=110, latest 2024-04-27=150; forecast=373*(150/110)=508.64. Output finite nonnegative 508.64."
      }
    }
  ]
}