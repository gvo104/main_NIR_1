{
  "directions": [
    {
      "title": "Multi-week averaged seasonal ratio",
      "hypothesis": "Averaging the last 6 weekly point-ratios (obs_i / nearest(obs_i_date - 364)) reduces variance in the intensity estimate compared to using only the most recent single ratio. Expected to reduce MAE on short-lag origins (28 of 35) where week-to-week ratio noise is largest, while preserving long-lag performance since the mechanism is identical for all origins.",
      "rationale": "Parent n036 (MAE 6638) uses only the last observation's ratio. Ancestor n007 (MAE 6252) used a 'recency adjustment' that outperformed the single-point approach. The 386-point MAE gap suggests the single-point ratio is noisier than a multi-week average. The short_lag recent rows show ratios varying week to week (e.g., 2516/2776≈0.91 vs 1440/~1200≈1.2), confirming meaningful variance that averaging would smooth.",
      "implementation_instructions": "Read history.csv and task.json as before. Compute S_target = nearest observation to (target_end_date - 364d) within ±14d, then ±28d. Let k = min(6, len(df)). For each of the last k observations (date_i, val_i), find nearest observation to (date_i - 364d) within ±14d then ±28d; if found and >0, compute ratio_i = val_i / that_value. Let valid_ratios be the list of computed ratios. If len(valid_ratios) >= 2: avg_ratio = mean(valid_ratios), clip to [0.5, 2.0], prediction = S_target * avg_ratio. If len(valid_ratios) == 1: prediction = S_target * clip(valid_ratios[0], 0.5, 2.0). If len(valid_ratios) == 0 or S_target is None/zero: fall back to mean of observations in target month ± 1 month; if empty, overall mean. Ensure finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"],
        "expected": "Prediction equals S_target * clip(mean of last 6 valid weekly ratios, 0.5, 2.0) where S_target = 4387 (nearest to 2023-11-25). The 2024-11-09 ratio is 2516/2776≈0.91; the 2024-11-02 ratio uses its own 364d-prior. Prediction should be in range [2193, 8774]."
      }
    },
    {
      "title": "Season-peak ratio for long-lag origins",
      "hypothesis": "For origins with target_lag > 60 days, the last observation is in spring and its point-ratio (clipped to 2.0) over-predicts fall intensity. Using the ratio of current-season peak (max admissions Oct 1–last obs) to prior-season peak (max admissions Oct 1–Apr 30 of prior year) gives a more robust intensity signal. Expected to reduce MAE on the 7 long-lag origins without affecting short-lag origins.",
      "rationale": "Parent n036 applies the same point-ratio to all origins. For long_lag (lag=203), the last obs is 2024-04-27 (2337) and its 364d-prior is ~2023-04-29 (909), giving ratio 2.57 clipped to 2.0, predicting 3422*2.0=6844. But the current season peak is 5911 (2024-03-23), and the prior season peak is likely ~4000-5000, giving a more moderate ratio of ~1.2-1.5. Ancestor n017 tried peak-ratio but used a 26-week sliding window that captured off-season; using full Oct–Apr season windows fixes this.",
      "implementation_instructions": "Read inputs as before. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 60: use multi-week averaged seasonal ratio (same as Direction 1: average last 6 weekly ratios, clip [0.5,2.0], multiply by S_target). If lag_days > 60: define current_season_mask = (date >= Oct 1 of the year containing last_obs_date) & (date <= last_obs_date); prior_season_mask = (date >= Oct 1 of prior year) & (date <= Apr 30 of prior year). current_peak = max(admissions in current_season_mask); prior_peak = max(admissions in prior_season_mask). If prior_peak > 0: peak_ratio = clip(current_peak / prior_peak, 0.5, 2.0); prediction = S_target * peak_ratio. If prior_peak <= 0 or S_target is None/zero: fall back to overall mean of all admissions. Ensure finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-03-23", "2024-04-27", "2023-11-18"],
        "expected": "Branch taken: lag=203 > 60, so season-peak ratio path. S_target = 3422 (2023-11-18 from calendar_rows). current_peak = 5911 (2024-03-23, max in Oct 2023–Apr 2024). prior_peak = max admissions in Oct 2022–Apr 2023 (available in 83-row history). Prediction = 3422 * clip(5911/prior_peak, 0.5, 2.0), which should be in range [1711, 6844]."
      }
    }
  ]
}