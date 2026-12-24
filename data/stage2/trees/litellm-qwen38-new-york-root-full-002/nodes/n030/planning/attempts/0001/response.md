{
  "directions": [
    {
      "title": "Smoothed multiplicative ratio (median of 3-week ratios)",
      "hypothesis": "Computing the interannual severity ratio as the median of the last 2-3 weekly ratios (instead of a single-week ratio) reduces noise from volatile weekly admissions, lowering MAE on short-lag origins where individual weeks fluctuate sharply (e.g., 0→5→7→15→55).",
      "rationale": "In the short_lag case, the last 5 observations are 7, 0, 5, 7, 15, 55. The single-week ratio 55/88≈0.625 may overstate the true interannual ratio if 55 is a transient spike. A median over 2-3 weekly ratios smooths this out while preserving the multiplicative seasonal signal.",
      "implementation_instructions": "1. Read history.csv and task.json as before. 2. For short lags (h≤8), compute the ratio for each of the last min(3, available) weeks: for week t (t=1..3 back from last obs), find the LY counterpart (date - 364d) within 21 days, and if LY_val≥10, compute ratio_t = obs_t / LY_val_t. 3. If at least 2 valid ratios exist, use the median as the smoothed ratio; otherwise fall back to the single-week ratio. 4. ratio_fc = smoothed_ratio * LY_target_val (as before). 5. Fit Holt's DEX via the same grid search. 6. Blend: prediction = 0.6 * ratio_fc + 0.4 * holt_fc. 7. Fallback: if fewer than 2 valid ratios, use the parent's original single-week ratio logic. If LY_current<10 or diff>21d, use the parent's 0.5/0.5 holt+analogue fallback. 8. For long lags (h>8), keep the parent's annual analogue unchanged. 9. Clip to ≥0, ensure finite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Forecast is finite and nonnegative; the smoothed ratio (median of weekly ratios for these 3 dates vs their LY counterparts) is used in place of the single 55/88 ratio, and the final prediction equals 0.6*(smoothed_ratio*LY_target) + 0.4*holt_fc."
      }
    },
    {
      "title": "Local trend extrapolation around analogue for long lags",
      "hypothesis": "Fitting a local linear trend to the 3-5 observations nearest the annual analogue date and extrapolating to the target captures the seasonal trajectory (rising/falling phase), improving long-lag forecasts where the single analogue point ignores the direction of the seasonal curve.",
      "rationale": "In the long_lag case, the analogue is 2023-11-18 with value 123. If admissions were rising through November 2023, the true mid-November 2024 value likely exceeds 123. The parent's single-point analogue discards this local trend information available in the history.",
      "implementation_instructions": "1. For long lags (h>8): compute analogue_target = target_end_date - 364d. 2. Find the 5 observations in history nearest to analogue_target (by calendar distance). 3. If ≥3 points exist within ±21 days of analogue_target: fit OLS linear regression of admissions on (date - analogue_target).days. Extrapolate to (target_end_date - 364d) offset, i.e., predict at x = (target_end_date - analogue_target).days (which is 0 since target_end_date - 364d ≈ analogue_target, so the prediction is the intercept). Actually, the correct approach: fit y = a + b*x where x = (obs_date - analogue_target).days for the nearby points. Then predict at x = 0 (the analogue date itself gives the intercept). Since we want the value AT the target (which corresponds to the analogue date), the intercept IS the trend-adjusted estimate. Alternatively, if we want to extrapolate slightly: the target maps to the analogue date, so the trend-adjusted value is simply the fitted value at x=0 (the intercept). Blend: prediction = 0.5 * intercept + 0.5 * y_closest (the single closest observation). 4. If fewer than 3 points within ±21d, fall back to the parent's single analogue. 5. Clip to ≥0, ensure finite. 6. Short-lag logic remains unchanged from the parent.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "Forecast is finite and nonnegative; the trend-adjusted long-lag prediction equals 0.5*(OLS intercept from nearby points around 2023-11-18) + 0.5*123, which will differ from the raw analogue of 123 if a local slope is detected."
      }
    }
  ]
}