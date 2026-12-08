{
  "directions": [
    {
      "title": "Uniform seasonal ratio for all origins",
      "hypothesis": "The parent's long-lag peak-ratio uses a 'prior window' that actually captures the off-season (May–Oct) rather than the prior flu season, inflating the ratio to the 3.0 clip and over-predicting November. Reverting to the n007 point-ratio (last_obs / its own 364-day-prior reference) for all origins compares the same seasonal phase across years and should reduce long-lag MAE while preserving short-lag performance.",
      "rationale": "n007 scored MAE 6252.5 while n017 (this parent) scored 7024.4; the 7 long-lag origins account for the regression. For the long_lag fixed input, the parent's prior window (2023-05-01 to 2023-10-28) is the off-season with peak ~500, while the recent window peak is ~5911, yielding ratio 5911/500≈12 clipped to 3.0 and prediction 3422×3.0=10266—far above plausible November values. The point-ratio 2337/909≈2.57 (clipped to 2.0) gives 6844, a more calibrated estimate.",
      "implementation_instructions": "Read history.csv and task.json. Compute h = (target_end_date - last_obs_date).days/7. Compute S_target via nearest-observation search at target_end_date - 364 days (±14 then ±28). For ALL origins (remove the h<=4 branch): compute S_recent via nearest-observation search at last_obs_date - 364 days (±14 then ±28). If S_recent found and >0: ratio = last_obs_value / S_recent, clipped to [0.5, 2.0]; prediction = S_target * ratio. If S_recent not found or zero: prediction = S_target. If S_target not found or zero: fall back to mean of observations in target_month ± 1 month; if empty, overall mean. Ensure finite nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Enters the uniform ratio branch (no h<=4 gate). S_recent found at 2023-04-29 (value 909). Ratio = 2337/909 ≈ 2.57, clipped to 2.0. Prediction = 3422 × 2.0 = 6844."
      }
    },
    {
      "title": "Multi-week mean seasonal ratio for long-lag",
      "hypothesis": "A single observation's ratio is noisy, especially during the steep decline phase where week-to-week values change rapidly. Averaging the ratio over the last 6 observations smooths this noise and produces a more stable season-intensity estimate, reducing variance in long-lag predictions where the last observation is already 23+ weeks before the target.",
      "rationale": "For the long_lag fixed input, the last 6 observations (5911, 5445, 4951, 3957, 2860, 2337) are in rapid decline. Using only the last value (2337/909≈2.57) captures the tail, but earlier values in the same window would have higher ratios against their (lower) seasonal references. The mean ratio over 6 weeks is less sensitive to any single week's anomaly and better represents the overall season-intensity shift.",
      "implementation_instructions": "Read history.csv and task.json. Compute h = (target_end_date - last_obs_date).days/7. Compute S_target via nearest-observation search at target_end_date - 364 days (±14 then ±28). If h <= 4: use single-observation ratio (last_obs / its S_recent, clipped [0.5, 2.0]) × S_target, same as n007. If h > 4: take the last K = min(6, len(df)) rows. For each row i, find its seasonal reference S_i via nearest-observation search at date_i - 364 days (±14 then ±28). Compute ratio_i = admissions_i / S_i for each row where S_i is found and > 0. If at least 2 valid ratios exist: mean_ratio = mean(ratios), clipped to [0.5, 2.0]; prediction = S_target * mean_ratio. If fewer than 2 valid ratios: fall back to single last-obs ratio (clipped [0.5, 2.0]) × S_target. If S_target not found or zero: fall back to mean of observations in target_month ± 1 month; if empty, overall mean. Ensure finite nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2023-11-18"],
        "expected": "Enters h>4 branch. Uses last 6 rows. Each row's 364-day-prior reference is searched. With ≥2 valid ratios, computes mean_ratio clipped to [0.5,2.0], multiplies by S_target=3422. Prediction is in range [1711, 6844]."
      }
    }
  ]
}