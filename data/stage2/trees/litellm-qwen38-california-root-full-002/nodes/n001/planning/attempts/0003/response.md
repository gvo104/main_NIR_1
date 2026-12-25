{
  "directions": [
    {
      "title": "Lag-aware persistence with 52-week seasonal fallback",
      "hypothesis": "When the latest released observation is within 14 days of target_end_date, the last released week is a direct estimate of current level; using it for the 28 short-lag origins should reduce MAE relative to always using the 52-week analogue, while retaining the parent's seasonal analogue for stale origins.",
      "rationale": "The annual analogue parent has aggregate MAE 896.857, whereas the persistence ancestor has 525.771, and 28 of 35 validation origins have target_lag_days=14, so fresh recent data is available for most origins.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, and keep rows on or before issue_date if present. If history is empty, write {\"prediction\": 0} and exit. Let latest be the last remaining date and gap=(target_end_date-latest).days. If gap<=14, forecast=float(latest admissions). Else use the parent's seasonal logic: analogue=target_end_date-364 days; if a row within 14 days of analogue exists, use its admissions; else use the median of rows with the analogue ISO week and ISO year; else use the median of rows from Nov 1 to Jan 31 in the analogue year; else use the overall median. If no usable rows, forecast=0. Clamp to finite nonnegative and write {\"prediction\": forecast} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "gap=14 selects the persistence branch, so prediction is 142 from the 2024-11-09 row, not the 2023-11-25 analogue value 459."
      }
    },
    {
      "title": "Multi-year same-week seasonal median for stale targets",
      "hypothesis": "For long-lag origins where the latest observation is many months before the target, one 52-week analogue can overfit a single season; taking the median of all available prior-year rows near the target's corresponding calendar week preserves seasonal phase while damping one-season noise, potentially lowering MAE on the 7 stale origins.",
      "rationale": "The parent uses only target_end_date minus 364 days (for long_lag, 2023-11-18=360) and discards other same-season rows available in the history, while 7 validation origins have target_lag_days from 161 to 203 days and no fresh autumn observations.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, and keep rows on or before issue_date if present. If history is empty, write {\"prediction\": 0} and exit. Let gap=(target_end_date-latest_history_date).days. If gap>60, build a candidate set: for k=1,2,... while target_end_date-364*k is at least the first history date, collect admissions from rows within 7 days of that anchor date. If candidates are nonempty, forecast=median(candidates). If no candidates, fall back to the parent's one-year nearest 14-day analogue, then ISO-week median, then Nov 1-Jan 31 median in the prior year, then overall median. If gap<=60, use the parent's original 52-week logic unchanged. No division is used. Clamp to finite nonnegative and write {\"prediction\": forecast} to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap=203 selects the stale seasonal branch; the supplied 2023-11-18 row (360) is included in the candidate set, and prediction is the median of available same-week candidates, or 360 if it is the only candidate."
      }
    }
  ]
}