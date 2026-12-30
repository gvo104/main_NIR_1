{
  "directions": [
    {
      "title": "Short-gap persistence restore",
      "hypothesis": "For the 28 origins with a 14-day gap, the latest published week is the strongest one-week-ahead signal. Replacing the parent's 3-week exponentially weighted average with last-value persistence should reduce smoothing bias and lower MAE when gap <= 28.",
      "rationale": "Ancestor n008 used last-value persistence for gap <= 28 and scored 403.29, while n018 with the parent's 3-week EWMA short branch scored 491.28 and n039 scored 504.53. Since 28/35 validation origins have a 14-day lag, the short branch dominates the aggregate score.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date; write ./working/prediction.json. If history is empty or has no finite admissions, output 0.0. Sort by date and let last_date be the maximum date. gap = (target_end_date - last_date).days. If gap <= 28: prediction = admissions at last_date; if that value is nonfinite, use the mean of finite admissions. If gap > 28: retain parent long branch: M=target month, W=ceil(day/7); select rows with month==M and wom==W; keep the maximum year present and mean those finite admissions; if no rows, use the closest row to target_end_date - 364 days within +/-14 days; if none, use overall mean of finite admissions. All means require a positive denominator. Ensure finite and max(0, prediction). Do not impute rows after issue_date.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2024-10-26"
        ],
        "expected": "gap = (2024-11-23 - 2024-11-09).days = 14, so the short branch is taken and the forecast equals the last observed admissions value 347."
      }
    },
    {
      "title": "Long-gap multi-year same-period seasonal",
      "hypothesis": "For gaps > 28 (161-203 days), recent rows are from a different seasonal phase. Averaging all available same month/week-of-month weeks across years should stabilize the long-gap analogue and lower MAE on the 7 long-lag origins by reducing single-year flu-severity noise.",
      "rationale": "n039 changed the long branch from the n008/n018 multi-year same-period average to most-recent-year only, and MAE rose from 491.28 to 504.53. The long_lag input contains an available same-period row, 2023-11-18 with admissions 652, confirming the seasonal branch is exercisable at issue date.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date; write ./working/prediction.json. If history is empty or has no finite admissions, output 0.0. Sort by date and compute gap from last_date to target_end_date. If gap <= 28: retain parent short branch: EWMA of last up to 3 rows with weights oldest-to-newest 1,2,4; n=1 last, n=2 (v1+2v2)/3, n>=3 (v1+2v2+4v3)/7. If gap > 28: M=target month, W=ceil(day/7); select all rows with month==M and wom==W. If matches nonempty, prediction = mean(matches.admissions) with denominator len(matches) > 0. If no matches, choose the closest row to target_end_date - 364 days within +/-14 days; if none, overall mean of finite admissions. Ensure finite and max(0, prediction). Do not impute future rows.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "gap = (2024-11-16 - 2024-04-27).days = 203 > 28; month=11, wom=ceil(16/7)=3; 2023-11-18 (652) is a match, so the multi-year mean branch runs. If it is the only match, output=652; otherwise output is the mean of all matches, including 652."
      }
    }
  ]
}