{
  "directions": [
    {
      "title": "Short-lag: blend seasonal ratio with absolute annual analogue",
      "hypothesis": "The pure seasonal ratio (last_value * row_b/row_a) can overshoot when the current season's trajectory is atypical relative to last year. Blending 70% ratio with 30% absolute annual analogue (row_b) hedges against ratio noise while preserving the level-adjustment signal. Expected benefit: reduced MAE on short-lag origins where the year-over-year ratio is extreme or row_a is small.",
      "rationale": "On the short_lag fixed input, last_value=347 (2024-11-09) is a large jump from 101 (2024-11-02), suggesting a flu surge onset. The ratio 701/462=1.517 amplifies this jump to 526.5, while the absolute analogue is 701. A blend at 578.85 sits between them, reducing sensitivity to a single noisy week while still tracking the current season's elevated level.",
      "implementation_instructions": "In the short-lag branch (gap <= 60 days): 1) Compute row_a and row_b as in the parent (closest observation to last_date-364d and target_end_date-364d within 14 days). 2) If both found and row_a > 0: ratio_pred = last_value * (row_b_value / row_a_value); abs_pred = row_b_value; prediction = 0.7 * ratio_pred + 0.3 * abs_pred. 3) Fallback if row_a or row_b not found or row_a == 0: prediction = last_value. 4) Clamp to max(0, prediction). No change to the long-lag branch. Required inputs: history.csv, task.json (same as parent).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Enters short-lag branch (gap=14<=60). row_a=462 (2023-11-11), row_b=701 (2023-11-25). Prediction = 0.7*347*(701/462) + 0.3*701 ≈ 578.8, which is between the pure ratio (526.5) and pure absolute (701)."
      }
    },
    {
      "title": "Long-lag: use only k=1 annual analogue",
      "hypothesis": "For long-lag origins (gap > 60 days), the most recent year's value at the target time (k=1) is the strongest single predictor. Averaging with k=2 and k=3 analogues from older, potentially different flu seasons introduces noise and dilutes the signal. Expected benefit: reduced MAE on the 7 long-lag origins by removing variance from older-year analogues.",
      "rationale": "The ancestor path demonstrates that k=1 outperformed multi-year averaging for short-lag (n036 MAE 359.89 vs n017 MAE 391.08). The same principle applies to long-lag: the parent's equal-weight mean of k=1,2,3 analogues gives undue weight to older seasons that may have different intensity or timing. On the long_lag fixed input, only k=1 (2023-11-18, value 652) and k=2 (2022-11-18) are available; k=3 is before the history start.",
      "implementation_instructions": "In the long-lag branch (gap > 60 days): 1) Find the closest observation to (target_end_date - 364 days) within 14 days. 2) If found: prediction = that observation's admissions value. 3) Fallback if not found: median of all observations in history. 4) Clamp to max(0, prediction). No change to the short-lag branch. Required inputs: history.csv, task.json (same as parent).",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18"],
        "expected": "Enters long-lag branch (gap=203>60). k=1 target = 2024-11-16 - 364d = 2023-11-18, found with value 652. Prediction = 652 (single value, not a mean with k=2)."
      }
    }
  ]
}