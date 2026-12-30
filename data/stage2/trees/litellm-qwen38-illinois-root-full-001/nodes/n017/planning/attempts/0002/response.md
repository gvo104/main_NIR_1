{
  "directions": [
    {
      "title": "Multiplicative Holt-Winters Seasonal Model",
      "hypothesis": "Flu admissions exhibit proportional seasonal variation (amplitude scales with level: peak ~200+ vs off-season ~0-20). Multiplicative HW should fit in-season data better than additive, particularly for the 28 short-lag origins where the model forecasts within the active seasonal cycle. Expected 2-5 MAE improvement over the parent's additive HW.",
      "rationale": "The parent's additive HW (n007, MAE=252.94) is the best ancestor. The data clearly shows the seasonal swing is proportional to level (peak ~216 vs off-season ~1-10), not a constant offset, which is the assumption additive HW makes.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. Sort by date, deduplicate. 2. Resample to W-SAT frequency over the full date range; fill gaps with linear interpolation then ffill. 3. Compute steps = (target_end_date - last_date).days // 7. If steps <= 0, forecast = last value. 4. If n_obs >= 105: fit ExponentialSmoothing(y+1, trend='add', seasonal='mul', seasonal_periods=52, initialization_method='estimated'); forecast = fit.forecast(steps)[-1] - 1. The +1 avoids log(0) for zero admissions. 5. If n_obs < 105 or multiplicative fit raises an exception: fall back to ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated') if n_obs>=105, else ExponentialSmoothing(y, trend='add', damped_trend=True, initialization_method='estimated'). 6. Clamp forecast to >= 0. 7. Write {'prediction': float(forecast)} to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09"],
        "expected": "With 111 rows >= 105, the multiplicative seasonal branch is taken. The forecast for target 2024-11-23 must be finite and > 0, reflecting the active seasonal ramp (recent values 27, 34; last year same period was 54-102)."
      }
    },
    {
      "title": "Peak-Ratio YoY Scaling for Seasonal Naive",
      "hypothesis": "The parent's SN scale (last_obs/ly_ref) is unstable when both observations sit at the seasonal tail (low, noisy values). Using the ratio of seasonal peaks (max of most recent Oct-Apr vs max of prior Oct-Apr) gives a more robust YoY intensity estimate, improving the 7 long-lag origins where last_obs is at the season's end.",
      "rationale": "In the long_lag case, last_obs=86 (2024-04-27, season tail) and ly_ref=19 (2023-04-29, prior season tail) yield scale=4.53, an extreme ratio driven by comparing two small noisy values at the same seasonal position rather than the true seasonal intensity difference.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. Sort, deduplicate. 2. Compute HW forecast exactly as in the parent (additive seasonal if >=105 obs, damped trend fallback). 3. For SN: find ly_target = nearest Saturday in history to (target_end_date - 364d). If distance > 14d, sn = hw. 4. Identify the most recent complete flu season: the Oct-Apr window containing the last observation. peak_current = max(admissions in that window). Identify the prior Oct-Apr window in history. peak_prior = max(admissions in that window). 5. If peak_prior > 0: scale = peak_current / peak_prior. Else scale = 1.0. 6. sn_forecast = ly_target_value * scale, clamped to >= 0. 7. Blend: if lag_days <= 21: w_hw=0.8, w_sn=0.2; else w_hw=0.5, w_sn=0.5 (raise HW weight from 0.3 since its seasonal extrapolation is more reliable over long ranges than the parent assumed). 8. forecast = w_hw*hw + w_sn*sn, clamped to >= 0. 9. Write to ./working/prediction.json. Fallback: if either Oct-Apr window has fewer than 4 observations, fall back to parent's last_obs/ly_ref scale.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-03-23", "2024-04-27"],
        "expected": "The peak of the 2023-24 season (Oct 2023 - Apr 2024) is identified as >= 216 (visible at 2024-03-23). The resulting scale = peak_current/peak_prior should be substantially less than 4.53 (the parent's unstable tail-to-tail ratio), yielding a more moderate SN forecast."
      }
    }
  ]
}