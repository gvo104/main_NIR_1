{
  "directions": [
    {
      "title": "Stale-lag seasonal analogue fallback",
      "hypothesis": "When the last released observation is more than 84 days before target_end_date, the parent's current-season ratio is computed from a stale, off-season value and can overstate the next season. Using the prior-year analogue at target_end_date - 364 days for these long-lag origins should reduce large errors on the 161-203 day validation origins while leaving 14-day origins on the parent ratio path.",
      "rationale": "The long_lag fixed input has target_lag_days 203, last observation 2024-04-27=163, prior-year last counterpart 2023-04-29=37, and prior-year target 2023-11-18=123. The parent would compute 163/37*123 approx 542, whereas the released November analogue is 123, indicating the stale ratio is unreliable.",
      "implementation_instructions": "Read task.json and history.csv, sort by date. Compute last_obs_date, last_value, and days_to_target = (target_end_date - last_obs_date).days. Define nearest(date, 7) to return the admissions value of the closest history date within 7 days, or None if none. Compute target_prior = nearest(target_end_date - 364 days). If days_to_target > 84: if target_prior is not None, prediction = target_prior; otherwise prediction = last_value. Otherwise use the parent ratio: base_prior = nearest(last_obs_date - 364 days); if base_prior is None or base_prior == 0 or target_prior is None, prediction = last_value; else ratio = clip(last_value/base_prior, 0.1, 10) and prediction = ratio * target_prior. Clamp prediction to nonnegative finite; if nonfinite set 0. Write {'prediction': prediction} to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "2024-11-16 minus 2024-04-27 is 203 days, so take the stale branch and use 2023-11-18=123, not 163/37*123 approx 542."
      }
    },
    {
      "title": "Fresh-lag multi-week intensity ratio",
      "hypothesis": "For 14-day origins the parent estimates season intensity from one latest week. Smoothing the intensity ratio over the last up to 4 valid current/prior-year week pairs should reduce single-week noise, improve short-lag MAE, and keep the same seasonal target analogue mechanism.",
      "rationale": "short_lag has noisy recent weeks 0, 5, 7, 15, 55 and explicit parent inputs 2024-11-09=55, 2023-11-11=88, target analogue 2023-11-25=178; the parent uses only 55/88=0.625 and discards adjacent recent weeks.",
      "implementation_instructions": "Read inputs and sort history. Compute last_obs_date and days_to_target. If days_to_target > 84, use a safe stale seasonal fallback: target_prior = nearest(target_end_date - 364 days, 7); prediction = target_prior if available else last_value. If days_to_target <= 84, collect the last up to 4 history rows. For each row d,v, find prior = nearest(d - 364 days, 7); if prior is not None and prior > 0, record ratio_i = v/prior. If no valid ratios, prediction = last_value. Otherwise smoothed_ratio = median(valid ratios) if len>=2 else the last chronological valid ratio; clip smoothed_ratio to [0.1, 10]. Find target_prior = nearest(target_end_date - 364 days, 7); if target_prior is None, prediction = last_value; else prediction = smoothed_ratio * target_prior. Clamp nonnegative finite; write JSON. nearest uses absolute date difference <=7 days and returns None if no match.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "days_to_target=14 triggers fresh branch; valid ratio set includes 55/88=0.625 and forecast is 178*smoothed_ratio, finite nonnegative, not the persistence-fallback branch."
      }
    }
  ]
}