{
  "directions": [
    {
      "title": "Year-to-year seasonal ratio scaling",
      "hypothesis": "The parent uses only the prior-year target analogue, ignoring the latest observed level. Scaling that analogue by the latest current/prior-year same-week ratio imports the current season's intensity and should improve both short and long lead times when seasons differ in level.",
      "rationale": "long_lag releases 2024-04-27=150, 2023-04-29=110, and 2023-11-18=373, giving a usable current/prior ratio 150/110 that the 52-week analogue parent discards.",
      "implementation_instructions": "Read task.json and history.csv; keep rows on or before issue_date and sort by date. If empty, write 0. Let d_last/x_last be the latest date/value. Compute b as the nearest admissions value within 14 days of target_end_date minus 364 days, and a as the nearest admissions value within 14 days of d_last minus 364 days; if tied, use the earliest date. If a is available, a > 0, and b is available, predict max(0, b * ratio), where ratio = x_last / a bounded between 0.25 and 4.0. If a is missing or zero, predict b if available. If b is missing, predict the mean of the last 4 rows or fewer. Ensure the value is finite and nonnegative, then write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"],
        "expected": "long_lag uses ratio branch: a=110 at 2023-04-29, b=373 at 2023-11-18, x=150 at 2024-04-27, prediction=373*(150/110) about 508.6."
      }
    },
    {
      "title": "Short-lag 3-week linear trend",
      "hypothesis": "For 14-day targets, the recent weeks' slope contains information about within-season acceleration or decline that a fixed prior-year analogue discards. Extrapolating the last 3 weeks should reduce errors when the current season is rising or falling faster than last year.",
      "rationale": "short_lag has 2024-10-26=63, 2024-11-02=95, and 2024-11-09=182, a clear recent rise that the parent's 2023-11-25=534 analogue does not directly reflect.",
      "implementation_instructions": "Read task.json and history.csv; keep rows on or before issue_date and sort by date. If empty, write 0. Let d_last be the latest date. If 0 <= target_end_date - d_last <= 21 days, take the last 3 rows or fewer. With one row, predict that row's admissions. With two or more rows, fit y = alpha + beta * ((date - first_date).days / 7) by least squares, predict at target_end_date, and if the least-squares denominator is zero or the result is nonfinite, use the last row's value; then replace negative values by 0. If the trend branch is unavailable or the gap is longer, predict the nearest admissions value within 14 days of target_end_date minus 364 days; if that is missing, use the mean of the last 4 rows or fewer; if none, use 0. Ensure finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "short_lag uses trend branch on 2024-10-26=63, 2024-11-02=95, 2024-11-09=182; extrapolating 14 days beyond 2024-11-09 gives about 291.8."
      }
    }
  ]
}