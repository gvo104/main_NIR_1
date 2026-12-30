{
  "directions": [
    {
      "title": "Capped damped multiplicative seasonal ratio",
      "hypothesis": "The parent's seasonal ratio can be extreme (e.g., 373/110=3.39 in the long_lag case), causing over-prediction. Capping the ratio to [0.5, 2.0] and reducing alpha to 0.1 limits the adjustment magnitude, pulling long-lag predictions closer to the known-good n000 persistence baseline (MAE 514.29 vs parent 516.36). Expected effect: reduces MAE on the 7 long-lag origins where the ratio exceeds 2.0.",
      "rationale": "The parent (MAE 516.36) is 2.07 worse than n000 (MAE 514.29). Since the 28 short-lag origins are identical in both, the entire gap comes from the 7 long-lag origins where the multiplicative ratio adds ~10 units of error per origin on average. The ratio in the long_lag example is 3.39, well above 2.0, confirming that extreme ratios drive the over-prediction.",
      "implementation_instructions": "Steps: (1) Read task.json and history.csv as in the parent. (2) If lag_days <= 28, use last observation (unchanged). (3) For long-lag: compute seasonal_target = target_end_date - 364d, ref_date = last_obs_date - 364d. Find closest observation within 7 days of each. (4) Compute ratio = seasonal_adm / ref_adm. (5) Cap ratio to [0.5, 2.0]. (6) prediction = max(0, last_obs * (1 + 0.1 * (capped_ratio - 1))). Fallback: if ref_adm is 0 or not found, or seasonal_adm not found, use last_obs. If history empty, use 0.0. Required inputs: ./input/history.csv, ./input/task.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2023-04-29", "2024-04-27"],
        "expected": "ratio = 373/110 = 3.39, capped to 2.0; prediction = 150*(1+0.1*(2.0-1)) = 165.0, which is between last_obs (150) and parent's 221.7"
      }
    },
    {
      "title": "Multi-week seasonal average for ratio components",
      "hypothesis": "A single-week observation for the seasonal reference is noisy. Averaging all history observations within ±14 days of the seasonal target and reference dates reduces variance in both the numerator and denominator of the ratio, yielding a more stable seasonal adjustment. Expected effect: smoother ratio estimates reduce over/under-prediction on long-lag origins where the single-point ratio is an outlier.",
      "rationale": "In the long_lag case, the seasonal target 2023-11-18 has value 373, but adjacent weeks 2023-11-11 (427) and 2023-11-25 (534) show high variance around that point. A 3-week average (444.67) better represents the seasonal level than a single week, reducing the chance that an anomalously low or high single week distorts the ratio.",
      "implementation_instructions": "Steps: (1) Read task.json and history.csv as in the parent. (2) If lag_days <= 28, use last observation (unchanged). (3) For long-lag: compute seasonal_target = target_end_date - 364d, ref_date = last_obs_date - 364d. (4) seasonal_adm = mean of all history admissions where |date - seasonal_target| <= 14 days. (5) ref_adm = mean of all history admissions where |date - ref_date| <= 14 days. (6) If no observations in either window, fall back to last_obs. (7) If ref_adm > 0: ratio = seasonal_adm / ref_adm; prediction = max(0, last_obs * (1 + 0.2 * (ratio - 1))). Otherwise fall back to last_obs. If history empty, use 0.0. Required inputs: ./input/history.csv, ./input/task.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2023-04-29", "2024-04-27"],
        "expected": "Seasonal numerator is mean of observations within 14d of 2023-11-18 (includes 2023-11-11=427, 2023-11-18=373, 2023-11-25=534, giving ~444.67), so ratio > 373/110 and prediction differs from parent's 221.7; result is finite and nonnegative"
      }
    }
  ]
}