{
  "directions": [
    {
      "title": "Single-year short-lag seasonal ratio",
      "hypothesis": "Using only the immediately prior year's target/current admissions ratio for short-lag origins should better capture the imminent seasonal step-up than averaging older years, lowering MAE on the 28 origins with a 14-day observation lag.",
      "rationale": "n007, which used a single-year seasonal ratio for short-lag, had lower aggregate MAE (370.82) than n017's multi-year averaged short-lag ratio (391.08) and the selected parent (402.01).",
      "implementation_instructions": "Modify the parent's gap<=60 branch only. Read task.json and history.csv; filter history to date <= issue_date. Let last_date/last_value be the final row. Compute a=last_date-364d and b=target_end_date-364d. Find the closest rows to a and b within 14 days. If both exist and a_value > 0, prediction = last_value * b_value / a_value. Do not average k=2 or k=3 ratios. If the ratio prerequisites fail (missing row or a_value == 0), use b_value if found, otherwise last_value. Leave the parent's gap>60 branch unchanged. Clamp to max(0, finite value) and write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap=14 uses short branch; 2023-11-11=462 and 2023-11-25=701 are found, so prediction = 347*701/462 ≈ 526.51 and older ratios are ignored."
      }
    },
    {
      "title": "Multi-year long-lag annual analogue",
      "hypothesis": "For gap>60 origins, averaging the closest prior-year observations for the target week over all available years should reduce single-season noise in the 7 long-lag origins (lags 161-203), especially when the most recent year is an outlier.",
      "rationale": "n017, which averaged available annual analogues for long-lag, scored 391.08 MAE, lower than selected parent n037's single-year k=1 long-lag analogue at 402.01; the aggregate difference suggests the k=1-only long-lag assumption is not helping overall.",
      "implementation_instructions": "Modify the parent's gap>60 branch only. Read task.json and history.csv; filter history to date <= issue_date. For k=1,2,3, compute t=target_end_date-364*k and find the closest row within 14 days. If found, append its admissions to an analogue list. If the list is nonempty, prediction = mean(analogues). If no analogue is found, prediction = median(all admissions) if history is nonempty, else 0. Leave the short-lag branch unchanged. Clamp to max(0, finite value) and write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18"
        ],
        "expected": "gap=203 uses long branch; 2023-11-18=652 is found, so the median fallback is not taken and 652 is included in the analogue mean; prediction is finite nonnegative."
      }
    }
  ]
}