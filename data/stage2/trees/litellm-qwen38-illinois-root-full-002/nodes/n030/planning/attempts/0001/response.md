{
  "directions": [
    {
      "title": "Exponential decay weighting for YoY ratio",
      "hypothesis": "During seasonal ramp-up, the most recent YoY ratio best estimates current intensity drift relative to last year. Exponential weighting with half-life ~1.5 weeks (lambda=0.6) assigns ~46% weight to the most recent ratio, capturing the current phase while retaining stability from older ratios. This should reduce the lag bias that equal-weight 3-ratio averaging introduces, improving MAE on the 28 short-lag origins toward or below n014's 261.26.",
      "rationale": "Parent n030 (MAE 316.26) regressed from n014 (MAE 261.26) by averaging 3 ratios equally. The short_lag case shows a strong ramp-up (2→1→5→12→27→34 over 6 weeks), where equal-weighting older, lower ratios pulls the prediction below the most-current seasonal intensity estimate.",
      "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute A = closest history value to (target_end_date - 365d) within 42 days. If A is None, fall back to last_obs_value. 3. If target_lag > 56, prediction = A (unchanged). 4. If target_lag <= 56: take last 4 observations (or fewer if n<4). For each, find its 365d analogue within 42 days; compute ratio vi/Bi where Bi>0. 5. Assign exponential weights w_k = lambda^k for k=0..(m-1) where k=0 is the most recent observation, lambda=0.6. Normalize weights to sum to 1. 6. weighted_ratio = sum(w_k * r_k) over valid ratios only (renormalize weights if some ratios are invalid). 7. Clamp weighted_ratio to [0.2, 5.0]. prediction = A * weighted_ratio. 8. Fallback: if fewer than 2 valid ratios, prediction = A. 9. Clamp to max(0, prediction); ensure finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Prediction should be strictly greater than the parent's equal-weight mean of the 3 ratios, because exponential weights assign ~46% to the most recent ratio (34/54≈0.63) versus ~33% each for equal-weight, and the ratios are increasing in a ramp-up."
      }
    },
    {
      "title": "Trend-adaptive ratio window",
      "hypothesis": "When the last 3 YoY ratios show a consistent monotonic trend (all increasing or all decreasing), the season is in a dynamic phase and only the most recent ratio is a valid estimate of current intensity. When ratios are roughly flat, averaging reduces noise. Switching between these two modes eliminates the lag bias during dynamic phases while preserving the stability benefit during stable phases, matching or exceeding n014's single-ratio performance.",
      "rationale": "The parent's equal-weight averaging of 3 ratios produced MAE 316.26, worse than n014's single-ratio MAE of 261.26. The short_lag case shows admissions rising from 5 to 34 over 3 weeks, implying the YoY ratios are likely monotonically increasing, so averaging introduces a systematic downward bias.",
      "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute A = closest history value to (target_end_date - 365d) within 42 days. If A is None, fall back to last_obs_value. 3. If target_lag > 56, prediction = A. 4. If target_lag <= 56: take last 3 observations. For each, find its 365d analogue within 42 days; compute ratio vi/Bi where Bi>0. 5. If fewer than 2 valid ratios, prediction = A. 6. If >= 2 valid ratios: compute the trend. Let r = sorted list of valid ratios in chronological order. If r is monotonically non-decreasing OR monotonically non-increasing (i.e., each successive ratio is >= or <= the previous), use ratio = most_recent_valid_ratio. Otherwise (non-monotonic), use ratio = mean(valid_ratios). 7. Clamp ratio to [0.2, 5.0]. prediction = A * ratio. 8. Clamp to max(0, prediction); ensure finite. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Given the strong upward trend in admissions (5→12→27→34), the YoY ratios are expected to be monotonically increasing, triggering the single-ratio branch. Prediction should equal A * (34/54) ≈ 102 * 0.63 ≈ 64.2, not the parent's lower equal-weight mean."
      }
    }
  ]
}