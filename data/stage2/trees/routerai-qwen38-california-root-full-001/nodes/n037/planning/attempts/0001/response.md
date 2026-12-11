{
  "directions": [
    {
      "title": "Seasonally scaled prior-year short-lag forecast",
      "hypothesis": "At the measured 14-day lead time, the prior-year target week contains the calendar-seasonal level, but absolute flu severity varies season-to-season. Scaling the prior-year target by the current latest week relative to the prior-year same latest week should improve short-lag origins when the current season is stronger or weaker than the previous one. It also makes each forecast depend on two prior-year calendar rows plus the latest observation, reducing repeated persistence-style outputs. This is distinct from the n017 long-lag peak-ratio mechanism because it uses only a local same-phase anchor at the 14-day horizon, not whole-season peaks.",
      "rationale": "The short_lag fixed input releases 2023-11-25=459 and 2023-11-11=231 while the current latest value is 2024-11-09=142, so the parent's short-lag branch discards a direct prior-year target and a same-phase level anchor.",
      "implementation_instructions": "Start from the parent program. Keep the empty-history behavior (prediction 0.0) and the long-lag lag_days > 28 branch unchanged. For lag_days <= 28: first compute parent_short exactly as in the parent: use the last min(6, n) rows, fit an OLS line against day offsets from the first date in that window, and if finite slope > 0 return 0.5*trend + 0.5*last_value, otherwise return last_value; if any numeric step fails, return last_value. Then set prior_target_date = target_end_date - 364 days and prior_current_date = last_date - 364 days. Find the nearest released row to prior_target_date within 7 days and the nearest released row to prior_current_date within 7 days. If either row is missing, or if the prior_current_value is nonpositive or nonfinite, set seasonal_pred = parent_short. Otherwise compute ratio = last_value / prior_current_value, cap ratio to [0.5, 2.0] for stability, and set seasonal_pred = prior_target_value * ratio. Clamp seasonal_pred to a finite nonnegative value. Final short-lag prediction = 0.5*parent_short + 0.5*seasonal_pred. If the final value is nonfinite, fall back to parent_short, then last_value. Finally clamp to [0, infinity] and write the JSON output. Fallbacks: missing history -> 0.0; missing prior-year rows or zero denominator -> parent_short; nonfinite coefficients -> parent_short/last_value.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2023-11-25",
          "2023-11-11",
          "2024-11-09"
        ],
        "expected": "The seasonal branch is active: 2023-11-25=459 and 2023-11-11=231 are found, current last 2024-11-09=142, ratio=142/231, seasonal candidate=459*142/231, and the written forecast is a finite nonnegative blend differing from pure persistence."
      }
    },
    {
      "title": "Short-lag 14-day trajectory analog blend",
      "hypothesis": "Weekly admissions often follow short epidemic trajectories rather than a straight six-week slope. At the measured 14-day horizon, a nonparametric analog using released past weeks with similar last 4 weeks and a known 14-day-ahead outcome can capture acceleration, peaks, or declines that the parent's linear trend smooths. It should reduce repeated persistence and origin-agnostic trend outputs by tying each forecast to the most similar released trajectory. This mechanism differs from the seasonal prior-year direction because it uses recent same-season pattern matching and realized 14-day-ahead outcomes rather than calendar-year scaling.",
      "rationale": "The short_lag recent rows show a volatile path 2024-10-19=70, 2024-10-26=130, 2024-11-02=89, and 2024-11-09=142; the parent fits a linear trend to the last six weeks and discards older released trajectories that may have continued similarly.",
      "implementation_instructions": "Start from the parent program. Keep the empty-history behavior and the long-lag lag_days > 28 branch unchanged. For lag_days <= 28, set H = lag_days, which is 14 for the fixed short case, and first compute parent_short exactly as in the parent. Build the current feature vector using offsets 0, 7, 14, and 21 days before last_date; for each offset find the nearest released row within 7 days. If any feature is missing, use parent_short. Build a candidate set from released history only: for each released date d such that d + H <= last_date, let y be the admissions value at the nearest released date to d + H within 7 days, and let the historical feature vector be the values at d, d-7, d-14, and d-21, each found by nearest released date within 7 days. Skip any candidate with missing y or missing features; this ensures the analog outcome is already released and matches the same H-day horizon. If no candidates exist, use parent_short. For each candidate compute distance = sum over the four features of abs(current_j - hist_j) / (1 + max(current_j, hist_j)); this avoids zero denominators. Select the candidate with minimum distance, breaking ties by earlier d. Set analog_pred = selected y. Final short-lag prediction = 0.5*analog_pred + 0.5*parent_short. If nonfinite, fall back to parent_short, then last_value. Clamp to [0, infinity] and write the JSON output. Fallbacks: missing current window or no candidates -> parent_short; nonfinite values -> parent_short/last_value; empty history -> 0.0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-19",
          "2024-10-26",
          "2024-11-09"
        ],
        "expected": "The current pattern includes 2024-10-19=70, 2024-10-26=130, and 2024-11-09=142; with the 111-row history at least one released 14-day-ahead candidate exists, so the analog branch writes a finite nonnegative blend."
      }
    }
  ]
}