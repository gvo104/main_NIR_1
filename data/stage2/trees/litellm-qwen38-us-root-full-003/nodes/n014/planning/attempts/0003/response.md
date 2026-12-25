{
  "directions": [
    {
      "title": "Short-lag blend of seasonal ratio and target analogue",
      "hypothesis": "The parent short-lag forecast uses only the last observed week and a single last-year ratio, which can be noisy when the current anchor or denominator is an outlier. Blending 50/50 with last year's target-week value should reduce single-week ratio variance while preserving the parent's seasonal adjustment, improving the 28 14-day-lag origins especially when the current week is unusually high or low relative to last year.",
      "rationale": "In short_lag, last_obs 2024-11-09 is 2516, the nearest last-year base 2023-11-11 is 2776, and the nearest last-year target 2023-11-25 is 4387, so the parent ratio gives about 3976, below the target analogue 4387; blending uses both the ratio adjustment and the absolute seasonal level.",
      "implementation_instructions": "Keep the parent regime split and edge cases. For gap_days <= 28, compute last_obs_date and last_obs_admissions from the final history row. Let obs_a be the closest row to target_end_date - 364 days and obs_b the closest row to last_obs_date - 364 days; consider a row valid only if it is within 28 days. If obs_a and obs_b are valid and obs_b_admissions > 0, ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions; otherwise ratio_pred = last_obs_admissions. If obs_a is valid and obs_a_admissions > 0, prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions; otherwise prediction = ratio_pred. If history is empty output 0.0; if one row output that row. Force finite nonnegative output and use only history.csv rows.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "gap_days=14 selects the short-lag blend; with values 2516, 4387, and 2776 it outputs (2516*4387/2776 + 4387)/2, finite and between 3976 and 4387, about 4181.6."
      }
    },
    {
      "title": "Long-lag damped year-over-year season scale",
      "hypothesis": "The parent long-lag branch uses only last year's target-week analogue and ignores the level change between the latest available season and the prior season. A small damped year-over-year scale from the last observation to its one-year-ago counterpart should improve the 7 long-lag origins when seasonal level is trending, while clamping prevents overreaction to one noisy week.",
      "rationale": "In long_lag, latest row 2024-04-27 is 2337 while the one-year-ago row 2023-04-29 is 909, a large visible YoY season-tail increase, whereas the parent would output the raw target analogue 2023-11-18=3422.",
      "implementation_instructions": "Keep the parent short-lag branch. For gap_days > 28, find base_analogue as the history row closest to target_end_date - 364 days; if no row is within 28 days, prediction=0.0 as in the parent. Otherwise base=that value. For the scale, current=last_obs_admissions and prior=the closest row to last_obs_date - 364 days, valid only if within 28 days. If prior is not valid, prior_admissions == 0, or current/prior is nonfinite, set scale=1.0. Otherwise raw=current/prior, scale=1 + 0.25*(raw - 1), and clamp scale to [0.80, 1.25]. prediction=base*scale. Preserve empty-history and one-row fallbacks and force finite nonnegative output.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "gap_days=203 selects the long-lag branch; base 2023-11-18=3422, current/prior=2337/909, damped scale clamps to 1.25, so prediction=3422*1.25=4277.5."
      }
    }
  ]
}