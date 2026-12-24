{
  "directions": [
    {
      "title": "Season-strength-scaled annual analogue for long-lag",
      "hypothesis": "For long-lag origins (7 of 35), the current season's data (e.g., April values for a November target) reveals the relative strength of this season versus last year. Scaling the annual analogue by the ratio of current-season level to last-year-same-period level should reduce MAE on these origins when the current season is notably stronger or weaker than last year.",
      "rationale": "In the long_lag fixed input, the last observed value is 2337 (2024-04-27) while the same calendar position last year (2023-04-29) is only 909. The raw annual analogue (2023-11-18 = 3422) does not account for this ~2.6x seasonal strength difference, likely under-predicting the November target.",
      "implementation_instructions": "1. Read task.json for target_end_date; read history.csv and sort by date. 2. Compute lag = (target_end_date - last_observed_date).days. 3. If lag > 28 (long-lag): (a) Compute analogue_date = target_end_date - 364 days. Find annual_analogue from history using the parent's fallback chain (exact match, ±7 days, same-month±1 prev-year median, last-52 median). (b) Compute current_avg = mean of the last min(4, len(df)) admissions values. (c) Compute ly_ref_date = last_observed_date - 364 days. Find ly_ref_value from history (exact match, then ±7 days). (d) If ly_ref_value is found and ly_ref_value > 0: season_ratio = current_avg / ly_ref_value; prediction = annual_analogue * season_ratio. (e) Fallback: if ly_ref_value not found or is 0, prediction = annual_analogue (raw analogue). 4. If lag <= 28: retain parent's seasonal ratio logic unchanged (LY_target * last_value/LY_pos, with damped trend fallback). 5. Clip prediction at 0. If no rows at all, prediction = 0. Ensure finite.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "The season-strength-scaled branch is taken (ly_ref_value found and > 0). Since current_avg (~3529) greatly exceeds ly_ref_value (~909), the season_ratio > 3, so prediction > 3422 (the raw annual analogue from calendar_rows 2023-11-18)."
      }
    },
    {
      "title": "Multi-week seasonal ratio for short-lag",
      "hypothesis": "Using the mean of the last 3 weeks (rather than just the last value) for the ratio numerator, paired with the mean of last year's same 3 weeks for the denominator, reduces sensitivity to single-week noise and produces a more stable seasonal ratio. Expected to reduce MAE on short-lag origins where a single week's value is an outlier relative to the recent trend.",
      "rationale": "In the short_lag fixed input, the recent values show a steep convex rise (287, 261, 548, 1070, 1440, 2516). The single-value ratio (2516/2776 = 0.906) may be less stable than a 3-week average ratio, especially when a single week is anomalously high or low relative to its neighbors.",
      "implementation_instructions": "1. Read task.json for target_end_date; read history.csv and sort by date. 2. Compute lag = (target_end_date - last_observed_date).days. 3. If lag <= 28 (short-lag): (a) Compute last_year_target_date = target_end_date - 364 days. Find LY_target from history (exact, ±7 days). (b) Select the last W = min(3, len(df)) rows from history. Compute recent_avg = mean of their admissions. (c) For each of these W rows, compute ly_date = row_date - 364 days. Find each ly_value from history (exact, ±7 days). (d) If all W ly_values are found and their mean > 0: LY_recent_avg = mean of the W ly_values; prediction = LY_target * (recent_avg / LY_recent_avg). (e) Fallback 1: if fewer than 2 of the W ly_values are found, fall back to the parent's single-ratio method (LY_target * last_value / LY_pos where LY_pos = find_closest(last_observed_date - 364)). (f) Fallback 2: if single-ratio also fails (LY_pos not found or 0), use damped trend (0.4 * OLS_slope * gap + last_value). 4. If lag > 28: retain parent's annual analogue logic unchanged. 5. Clip at 0. If no rows, prediction = 0. Ensure finite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "The multi-week seasonal ratio branch is taken: LY_target (2023-11-25 = 4387) is found, and all 3 corresponding LY positions (2023-10-28, 2023-11-04, 2023-11-11) are found in history with mean > 0. Prediction = 4387 * (mean(1070,1440,2516) / LY_3wk_mean), which is positive and finite, distinct from the parent's single-ratio value of ~3976."
      }
    }
  ]
}