{
  "directions": [
    {
      "title": "Short-lag latest-week persistence",
      "hypothesis": "When the latest released observation is within 14 days of target_end_date, that week is the best available current-level signal; using only it should lower MAE on the 28 short-lag origins by avoiding dilution with older, possibly different-level weeks.",
      "rationale": "Ancestor n004 with lag-aware persistence had aggregate MAE 516.03, below parent n025's 656.86. In fixed short_lag, the parent's 3-week weighted value would be 0.5*142 + 0.3*89 + 0.2*130 = 123.7, while the latest 2024-11-09 value is 142.",
      "implementation_instructions": "Implement a full program that reads ./input/task.json and ./input/history.csv, parses target_end_date, sorts history by date, and keeps only rows on or before issue_date. If history is empty, write prediction 0. Compute gap in days from the latest released date to target_end_date. If gap <= 14, replace the parent short-lag weighted average with forecast equal to the admissions value of the latest row; do not use older weeks. If gap > 14, keep the parent long-lag logic unchanged. No ratios or denominators are used. Coerce the result to float; if it is NaN or infinite, use 0; clamp negative values to 0; write ./working/prediction.json as a JSON object with prediction set to that number. No external data or randomness.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "Short-lag branch triggers because 2024-11-09 to target_end_date 2024-11-23 is 14 days, and prediction equals 142.0, the admissions value on 2024-11-09."
      }
    },
    {
      "title": "Long-lag 364-day seasonal analogue primary",
      "hypothesis": "When the latest released observation is more than 14 days before target_end_date, the value from 364 days before target_end_date is a calendar-matched estimate of the target week's seasonal level; using it before broad month-window pooling should improve winter long-lag origins where the prior-year week is present.",
      "rationale": "n011 changed the long-lag branch to a multi-year month-window median and had aggregate MAE 534.66, worse than n004's 516.03. In fixed long_lag, target 2024-11-16 minus 364 days is 2023-11-18, a supplied calendar row with admissions 360.",
      "implementation_instructions": "Implement a full program with the same input handling and empty-history zero fallback. Keep the parent short-lag branch unchanged. For gap > 14, compute analogue_date = target_end_date - 364 days. Find the released history row with the smallest absolute day distance to analogue_date; if several rows tie, choose the earliest date. If the minimum distance is <= 14 days, set forecast to that row's admissions value. Otherwise fall back to the existing parent long-lag logic: month-window median if at least two rows match target_month-1 through target_month+1, then ISO-week/season/overall median fallbacks. Ensure no empty candidate set is used for a forecast; if a candidate set is empty, proceed to the next fallback. No ratios or denominators are used. Coerce to finite nonnegative float and write ./working/prediction.json deterministically.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "Long-lag branch triggers because latest 2024-04-27 to target 2024-11-16 is 203 days; the 364-day analogue is 2023-11-18, present in the input, so prediction equals 360.0."
      }
    }
  ]
}