{
  "directions": [
    {
      "title": "Multi-year same-week median for long gaps",
      "hypothesis": "When the latest released observation is more than 90 days before target_end_date, the target is in a different seasonal phase from the last row. A median of all available prior-year same-week (±7 days) admissions should provide a more robust seasonal level than a single annual analogue or persistence, expected to reduce MAE on the seven long-lag origins while leaving short-lag origins as persistence.",
      "rationale": "The diagnostic shows the parent repeats n000 persistence; long_lag exposes the discarded signal: last 2024-04-27=266, target 2024-11-16, and prior-year same-week 2023-11-18=652 is available, a large seasonal contrast the parent does not use.",
      "implementation_instructions": "Read task.json for target_end_date and issue_date. Read history.csv, parse date, sort by date, keep rows with date <= issue_date and finite nonnegative admissions. If no rows remain, write 0. Let last_val be the last admissions value and last_date the last date. Let gap=(target_end_date-last_date).days. If gap > 90, build a seasonal candidate set: for k=1 to 4, set anchor=target_end_date-364*k days and include every row whose date is within 7 days inclusive of anchor. If the candidate set count is greater than 0, prediction=median(candidate admissions); otherwise prediction=last_val. If gap <= 90, prediction=last_val. If prediction is not finite or negative, set prediction=0. Fallbacks: empty candidate set -> persistence; no rows -> 0; median denominator is guarded by the count > 0 check.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap=203>90, so the long-gap branch is selected; the ±7d window around 2023-11-18 is nonempty because it contains 652, so the prediction is the seasonal-branch median, not the persistence fallback."
      }
    },
    {
      "title": "Gated seasonal blend for short gaps",
      "hypothesis": "When gap <= 14 and the last observation is materially below or above the exact prior-year same-week value, a conservative 0.7/0.3 blend toward that seasonal reference can correct persistence during seasonal onset or decay. Unlike n011's recency-weighted 3-week average, this triggers only when the prior-year same week disagrees with the last observation, expected to help short-lag cases such as the supplied one without changing ordinary persistence.",
      "rationale": "The diagnostic shows the parent repeats n000 persistence; short_lag shows 2024-11-09=347 is a jump from 101 while the exact prior-year same-week 2023-11-25=701 is available, so the parent may understate the seasonal level.",
      "implementation_instructions": "Read task.json for target_end_date and issue_date. Read history.csv, parse date, sort by date, keep rows with date <= issue_date and finite nonnegative admissions. If no rows remain, write 0. Let last_val be the last admissions value and gap=(target_end_date-last_date).days. If gap <= 14, set anchor=target_end_date-364 days. Find ref: use the exact row at anchor if present; otherwise use the nearest row within 7 days, choosing minimum absolute day difference and, on ties, the earlier date. If ref exists, ref > 0, and last_val < 0.75*ref or last_val > 1.25*ref, prediction=0.7*last_val + 0.3*ref; otherwise prediction=last_val. If gap > 14, prediction=last_val. If prediction is not finite or negative, set prediction=0. Fallbacks: missing seasonal reference or ref=0 -> persistence; no rows -> 0; no division by zero because ref > 0 is required.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "gap=14, exact prior-year same-week 2023-11-25=701 exists; since 347 < 0.75*701=525.75, the gated blend is selected and prediction is 0.7*347 + 0.3*701 = 453.2."
      }
    }
  ]
}