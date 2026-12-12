{
  "directions": [
    {
      "title": "Short-lag robust level via 3-week median",
      "hypothesis": "The last single observation is susceptible to weekly noise (e.g., the dip from 130 to 89 in the short_lag recent rows). Replacing L with the median of the last 3 observations yields a more stable level estimate, reducing MAE on short-lag origins (28 of 35) where a single anomalous week would otherwise pull the 0.75-weighted level term off the true trajectory.",
      "rationale": "In the short_lag fixed input, the last six values are 30, 30, 70, 130, 89, 142. The week 2024-11-02 (89) is a clear dip relative to its neighbours (130, 142). The parent uses L=142 directly; a 3-week median (130, 89, 142 → 130) would be less sensitive to a single-week spike or dip, giving a more representative current-season level for the 0.75-weighted term.",
      "implementation_instructions": "1. Load history.csv and task.json as in the parent. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 28 (short-lag branch): set L_robust = median of the last min(3, n) admissions values (use np.median on the tail of the admissions column). 4. Compute P and S exactly as in the parent (find_nearest_obs with max_days=7). 5. If P missing: prediction = L_robust. 6. If S missing or S <= 0: prediction = 0.75*L_robust + 0.25*P. 7. Otherwise: r = L_robust/S clipped to [0.25, 4.0]; r_s = 1 + 0.25*(r-1); seasonal = P * r_s; prediction = 0.75*L_robust + 0.25*seasonal. 8. Long-lag branch (>28 days): unchanged from parent (seasonal naive with median fallback). 9. Fallback: empty history → 0. Clamp prediction to >= 0 and finite. Required inputs: history.csv, task.json. No new external data needed.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "L_robust = median(130, 89, 142) = 130; prediction uses 0.75*130 + 0.25*seasonal where seasonal is computed with r = 130/231 clipped, r_s = 1+0.25*(130/231-1); final prediction is between 190 and 210."
      }
    },
    {
      "title": "Long-lag season-to-season ratio with conservative clip",
      "hypothesis": "For long-lag origins (7 of 35, lags 161–203 days), the parent's seasonal naive uses only the prior-year same-week value and ignores whether the current season is running stronger or weaker than last year. A conservative season-to-season ratio (current recent level / prior-year same-period level, clipped to [0.5, 2.0]) applied to the prior-year target can correct systematic inter-season shifts, reducing MAE on the 7 long-lag origins.",
      "rationale": "In the long_lag fixed input, the last observation is 2024-04-27 (151) and the prior-year same-period observation is 2023-04-29 (26). The raw ratio 151/26 ≈ 5.8 is extreme because the denominator is very small (early-season, low counts). Clipping to 2.0 gives an adjusted prediction of 360*2.0 = 720, which is likely too high; a blend of 0.7*seasonal_naive + 0.3*adjusted (0.7*360 + 0.3*720 = 468) is more conservative. The key observation is that the current spring is substantially above last spring, suggesting the current fall/winter may also be above last year's, so the pure seasonal naive (360) likely under-predicts.",
      "implementation_instructions": "1. Load history.csv and task.json. 2. Compute lag_days. 3. If lag_days > 28 (long-lag branch): a) Find prior_year_target = target_end_date - 364 days; get P = nearest obs within 7 days (seasonal naive value). b) Find prior_year_last = last_date - 364 days; get S = nearest obs within 7 days. c) If P missing: prediction = median of all admissions. d) If S missing or S <= 0: prediction = P (fall back to seasonal naive). e) Otherwise: ratio = last_value / S; ratio_clipped = max(0.5, min(2.0, ratio)); adjusted = P * ratio_clipped; prediction = 0.7 * P + 0.3 * adjusted. 4. Short-lag branch: unchanged from parent. 5. Fallback: empty history → 0. Clamp to >= 0 and finite. Required inputs: history.csv, task.json. The ratio uses only observations already in history.csv (no future data).",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "P=360 (2023-11-18), S=26 (2023-04-29), last_value=151 (2024-04-27); ratio=151/26≈5.8 clipped to 2.0; adjusted=360*2.0=720; prediction=0.7*360+0.3*720=468.0, which is greater than the parent's seasonal-naive prediction of 360."
      }
    }
  ]
}