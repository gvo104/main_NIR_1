{
  "directions": [
    {
      "title": "Persistence short-lag, seasonal naive long-lag",
      "hypothesis": "The parent's individual-week ratio mechanism (median of up to 3 ratios) is too noisy for weekly flu admissions, which have high week-to-week variance. Reverting short-lag to persistence (last observed value) removes this noise source while retaining the parent's reasonable long-lag seasonal naive. Expected effect: MAE improves from ~585 toward ~516 (n002 level) on the 28 short-lag origins where the ratio mechanism is active.",
      "rationale": "Ancestor n002 (persistence) achieved MAE 516.03; the parent's ratio scaling regressed to 584.70. The 28 short-lag origins (14-day lag) are where the ratio mechanism operates, and the regression is concentrated there. The long-lag mechanism (prior-year same-week) is unchanged and was not the source of the regression.",
      "implementation_instructions": "Read task.json for target_end_date and history.csv. Parse dates, sort by date. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28: prediction = last observed admissions value (persistence). If lag_days > 28: compute prior_year_target = target_end_date - 364 days; find the observation in history closest to prior_year_target within 7 days; if found, prediction = that value; else prediction = median of all admissions. Fallback: if history is empty, prediction = 0. Clamp to [0, inf]. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Lag is 14 days (2024-11-23 minus 2024-11-09), which is <= 28, so the short-lag persistence branch is taken. Prediction equals the last observed value, 142.0."
      }
    },
    {
      "title": "Aggregate seasonal ratio with 12-week window",
      "hypothesis": "The parent's ratio concept (scale prior-year target by current/prior intensity) is sound but its 3-week individual ratio is too noisy. Using a 12-week median for both numerator and denominator reduces variance by a factor of roughly sqrt(12) per side, yielding a stable intensity ratio. Expected effect: captures the true seasonal intensity shift (current season is clearly milder than prior year in the short_lag case: recent values 30-142 vs prior-year 459) without the per-week noise that hurt the parent.",
      "rationale": "In the short_lag case, recent admissions (30, 30, 70, 130, 89, 142) are far below the prior-year target-week value of 459, indicating a milder season. The parent's 3-ratio median cannot reliably estimate this ~0.3 intensity ratio from individual weeks. A 12-week median ratio would be more stable and better calibrated.",
      "implementation_instructions": "Read task.json and history.csv as before. Compute lag_days. If lag_days <= 28: (1) prior_year_target = target_end_date - 364 days; find nearest observation within 14 days; if not found, fall back to persistence (last value). (2) Build a 12-week window ending at the last observed date: take up to 12 most recent observations. (3) For each observation in that window, compute its prior-year date (364 days earlier) and find the nearest observation within 14 days in history. (4) Collect all (current_value, prior_value) pairs where prior_value > 0. (5) If at least 4 valid pairs exist: ratio = median(current_values) / median(prior_values); clamp ratio to [0.1, 5.0]; prediction = prior_year_target_value * ratio. (6) If fewer than 4 valid pairs: fall back to persistence (last observed value). If lag_days > 28: same as parent (prior-year same-week within 7 days, else median). Fallback for empty history: prediction = 0. Clamp final to [0, inf].",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-10-05", "2023-11-25"],
        "expected": "Lag is 14 days, entering the short-lag aggregate ratio branch. The prior-year target (2023-11-25) has value 459. The 12-week window of current observations (ending 2024-11-09) will be compared to their 364-day-prior counterparts. Given current values are well below prior-year levels, the ratio will be < 1.0, producing a prediction substantially below 459 but above 0, in the range [50, 300]."
      }
    }
  ]
}