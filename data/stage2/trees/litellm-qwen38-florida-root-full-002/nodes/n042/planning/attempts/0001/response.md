{
  "directions": [
    {
      "title": "Local window average analogue",
      "hypothesis": "Averaging all observations within ±14 days of the analogue date reduces week-to-week noise in the seasonal reference level. Expected effect: lower MAE from reduced variance in the analogue estimate, particularly when the single closest point is an outlier relative to neighboring weeks.",
      "rationale": "The parent's find_closest_value returns a single data point within ±7 days. In the short_lag case, adjacent weeks in Nov 2023 show 462 (Nov 11) and 701 (Nov 25) — a 52% swing between consecutive weeks. A 4-week local average captures the seasonal level more robustly than any single point.",
      "implementation_instructions": "Replace find_closest_value with a local_window_average function: given a target_date and the sorted history df, select all rows where |row.date - target_date| <= 14 days and return the mean of their admissions. If zero rows fall in the window, expand to ±21 days. If still zero, return None (triggering the existing persistence fallback). Apply this in both branches: for short-gap, use local_window_average for both A (around target_end_date - 364d) and B (around last_obs_date - 364d); for long-gap, use it for A (around target_end_date - 364d). All other logic (gap threshold, weight formula, fallbacks) remains unchanged. Required inputs: history.csv, task.json. Fallback: if local_window_average returns None for a required value, use the existing persistence fallback.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2023-11-11"],
        "expected": "The smoothed A (window around 2023-11-23, ±14d) includes both 2023-11-25 (701) and 2023-11-11 (462), so A_smoothed is strictly between 462 and 701, and the resulting prediction differs from the parent's single-point ratio of 347*(701/462)."
      }
    },
    {
      "title": "Multi-year seasonal ratio",
      "hypothesis": "Averaging the seasonal ratio (target_analogue / lastobs_analogue) across all available year-offsets reduces the impact of a single anomalous flu season on the ratio. Expected effect: more stable ratio and lower MAE when 2+ years of history are available, since one year's unusually mild or severe peak no longer dominates.",
      "rationale": "The parent computes a single ratio A/B from one year (2023 in the short_lag case). With 111 rows of history spanning ~2.1 years (Sep 2022 to Nov 2024), a second year-offset (y=2, targeting Nov 2022) is available. Flu seasons vary substantially in peak height, so averaging ratios across years stabilizes the estimate.",
      "implementation_instructions": "In the short-gap branch, iterate y=1,2,3,... up to a maximum of 3. For each y, compute A_y = value closest to (target_end_date - 364*y) within ±7 days, and B_y = value closest to (last_obs_date - 364*y) within ±7 days. If A_y is not None and B_y > 0, record ratio_y = A_y / B_y. After the loop, if at least one valid ratio exists, prediction = last_obs_value * mean(valid_ratios). If no valid ratios, fall back to persistence. In the long-gap branch, similarly compute A_y for each y and average the valid A_y values to get A_avg, then use the existing gap-adaptive blend w*A_avg + (1-w)*last_obs_value. Fallback: if no valid A_y in long-gap, use persistence. Required inputs: history.csv, task.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"],
        "expected": "With 111 rows (~Sep 2022 to Nov 2024), both y=1 (Nov 2023 analogues: 701 and 462) and y=2 (Nov 2022 analogues) are in history. The code should find 2 valid ratios and compute prediction = 347 * mean(ratio_2023, ratio_2022), which differs from the parent's 347 * ratio_2023 alone."
      }
    }
  ]
}