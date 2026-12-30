{
  "directions": [
    {
      "title": "Damped seasonal-ratio short-lag forecast",
      "hypothesis": "The prior-year two-week growth ratio contains seasonal acceleration information that the parent's short-lag branch discards. Applying half of that ratio to the current level should improve 14-day-lag origins when fall/winter timing is similar year to year while limiting overadjustment if the current season is weaker or stronger.",
      "rationale": "In the short_lag case, last observation 2024-11-09 is 34; the prior-year base near 2023-11-10 is 2023-11-11=54, and the prior-year target anchor near 2023-11-24 is 2023-11-25=102, showing a large prior-year increase that the parent does not use.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. Compute last_obs_date and lag_days = target_end_date - last_obs_date. If lag_days <= 28 and n_rows >= 2: find the closest history date to last_obs_date - 365 days within 14 days (base) and the closest history date to target_end_date - 365 days within 14 days (anchor). If both exist and base admissions > 0, set ratio = anchor / base, clip ratio to [0.5, 2.0], and predict last_value * (1 + 0.5 * (ratio - 1)). If base is missing or zero, or either anchor is missing, fall back to the parent short rule: last_value + 0.3 * (last_value - previous_value), or last_value if fewer than 2 rows. If lag_days > 28, keep the parent long-lag seasonal-naive logic: closest row to target_end_date - 365 days within 14 days; otherwise mean of up to 3 nearest; if n_rows < 53 use month median; if empty predict 0. Ensure the final value is finite and nonnegative before writing ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Short-lag seasonal-ratio branch with last=34, base=54, anchor=102; prediction=34*(1+0.5*(102/54-1))=49.1111."
      }
    },
    {
      "title": "Near-exact long-lag seasonal anchor",
      "hypothesis": "For the seven long-lag origins, a previous-year observation only a few days from the target is a near-exact seasonal analogue. Using that single anchor when within 7 days, and otherwise taking the median of the three nearest prior-year rows, should reduce long-lag MAE by preserving exact matches and smoothing only poorly matched targets.",
      "rationale": "In the long_lag case, target_end_date is 2024-11-16, so target_end_date - 365 days is 2023-11-17; the supplied calendar row 2023-11-18=72 is within 1 day and should be selected by the near-exact branch.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, predict 0. Compute last_obs_date and lag_days = target_end_date - last_obs_date. If lag_days > 28: if n_rows < 53, use the parent month-median fallback (target month plus one month each side, then overall median if empty). Otherwise compute date differences to target_end_date - 365 days. If the closest observation is within 7 days, predict that observation's admissions. Otherwise take the up-to-three nearest observations by absolute date difference and predict their median. If lag_days <= 28, keep the parent short-lag momentum rule: last_value + 0.3 * (last_value - previous_value), or last_value if fewer than 2 rows. Ensure the final value is finite and nonnegative before writing ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "Long-lag branch: target-365 is 2023-11-17, nearest 2023-11-18=72 is within 7 days, so prediction=72."
      }
    }
  ]
}