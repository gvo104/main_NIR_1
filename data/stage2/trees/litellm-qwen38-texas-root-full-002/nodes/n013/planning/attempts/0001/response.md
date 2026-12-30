{
  "directions": [
    {
      "title": "Short-lag persistence with long-lag seasonal naive",
      "hypothesis": "For target_lag_days <= 28, the latest released week is the most direct signal of the current influenza hospitalization level. Persistence should lower MAE when admissions are rising or falling and avoids repeated flattened 3-week averages across adjacent origins. For target_lag_days > 28, the prior-year same-week anchor remains the main seasonal signal.",
      "rationale": "Ancestor n000 persistence baseline has MAE 514.2857, lower than selected parent MAE 685.6.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and keep rows with date <= min(issue_date, target_end_date). If no rows remain, write 0. Let last_date be the maximum remaining date and target_lag_days = target_end_date - last_date. If target_lag_days <= 28, prediction = admissions of the last row. If target_lag_days > 28, anchor = target_end_date - 365 days. Find the nearest row to anchor within 7 days, breaking ties by earlier date; if none, find the nearest row within 35 days; if still none, prediction = median of the last min(12, len) rows, or median of all rows if fewer. If a seasonal row is found, prediction = that row's admissions. Clip to >=0 and write finite JSON. This preserves the parent interface and makes short-lag outputs depend on the latest target-specific observation rather than a shared average.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "target_lag_days=14 selects the short branch, so prediction equals the latest released value 182."
      }
    },
    {
      "title": "Long-lag seasonal anchor with shrunk spring ratio",
      "hypothesis": "For target_lag_days > 28, the prior-year same-week value is the primary seasonal signal. A bounded current-spring/prior-spring ratio, shrunk 25% toward 1, uses additional released intensity information without the full-ratio noise seen in n005; it should improve long-lag MAE when the current season is unusually strong or weak.",
      "rationale": "n005 full seasonal ratio scaling has MAE 704.4987, worse than parent MAE 685.6, indicating full multiplicative seasonal scaling is too aggressive.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and keep rows with date <= min(issue_date, target_end_date). If no rows remain, write 0. Let last_date be the maximum remaining date and target_lag_days = target_end_date - last_date. If target_lag_days <= 28, prediction = admissions of the last row. If target_lag_days > 28, let A be the nearest admissions row to target_end_date - 365 days within 7 days, breaking ties by earlier date; if none, use nearest within 35 days. Let C be the admissions at last_date. Let S be the nearest admissions row to last_date - 365 days within 7 days, breaking ties by earlier date. If A is missing, prediction = median of the last min(12, len) rows, or median of all rows. If A is found, set factor = 1.0; if S is found and S > 0, r = C / S, clip r to [0.8, 1.25], and factor = 1 + 0.25 * (r - 1). If S is missing or S <= 0, keep factor = 1.0. prediction = A * factor. Clip to >=0 and write finite JSON. This avoids zero-denominator division and keeps long-lag fallbacks target-specific rather than a single repeated constant.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "target_lag_days=203 selects long branch; A=373, C=150, S=110, clipped ratio 1.25 gives factor 1.0625 and prediction 396.3125."
      }
    }
  ]
}