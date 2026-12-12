{
  "directions": [
    {
      "title": "Exponentially distance-weighted prior-year window",
      "hypothesis": "During a rising or falling flu epidemic, weeks closer to the target week in the prior year are more representative of the epidemic level at that specific point in the season. Replacing the uniform ±14-day window mean with exponential distance weighting (decay scale τ=14 days) reduces bias from averaging across a changing epidemic phase, improving the 7 long-lag origins (lag 161–203 days) where the parent's uniform mean can be skewed by asymmetric epidemic shape within the window.",
      "rationale": "The parent's ±14-day uniform window mean (MAE 516.05) improved over a single-point lookup, but a uniform average over up to 4 weeks in a rapidly changing epidemic (e.g., the 2023-24 season peaked around 459 admissions per the calendar rows) can over- or under-estimate the level at the exact target week. Distance weighting preserves the benefit of multi-week smoothing while anchoring more tightly to the nearest prior-year week.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv as in the parent. Sort by date, coerce admissions to numeric, filter to finite rows. Compute lag_days = (target_end_date - last_finite_obs_date).days. If lag_days <= 28: prediction = last finite admissions (persistence, unchanged). If lag_days > 28: prior_date = target_end_date - 364 days. Compute date_diff = |row_date - prior_date| in days for all finite rows. Select rows where date_diff <= 21 (slightly wider window to capture more data). Compute weight_i = exp(-date_diff_i / 14.0). If sum of weights > 0: prediction = sum(weight_i * admissions_i) / sum(weight_i). Fallback if no rows within 21 days: mean of last min(4, n) finite admissions, or 0 if none. Clamp to [0, inf). Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2023-04-29"],
        "expected": "The row at 2023-11-18 (admissions=360) has date_diff=0 from prior_date and thus the highest weight (exp(0)=1.0). The forecast must be within 25% of 360 (i.e., between 270 and 450), confirming the exact prior-year week dominates the weighted average."
      }
    },
    {
      "title": "Median-of-last-3 short-lag with outlier guard",
      "hypothesis": "The last single observation for short-lag (lag=14 days) is susceptible to single-week reporting noise or transient spikes in admissions. Replacing persistence with the median of the last 3 finite observations reduces variance from isolated anomalies while remaining close to the last value when the series is stable. Expected benefit: small MAE reduction across the 28 short-lag origins, which dominate the overall score.",
      "rationale": "In the short_lag fixed input, the last three values are 130, 89, 142 (median=130 vs last=142, a 9% difference). The 3-week OLS slope (MAE 541) and seasonal ratio (MAE 589) were both worse than persistence (MAE 526), confirming that trend and seasonal signals are unreliable at this horizon. The median of 3 is a minimal robustness improvement that does not introduce a trend component.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv as in the parent. Sort by date, coerce admissions to numeric, filter to finite rows. Compute lag_days = (target_end_date - last_finite_obs_date).days. If lag_days <= 28: take the last min(3, n_finite) finite admissions values and set prediction = their median (use numpy.median). If n_finite == 1, median equals that single value (reduces to persistence). If n_finite == 0, prediction = 0. If lag_days > 28: use the parent's ±14-day uniform window mean with the same fallback (mean of last min(4,n) finite, or 0). Clamp to [0, inf). Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "The last three finite admissions values are 130, 89, 142. Their median is 130. The forecast must equal exactly 130.0, confirming the median-of-last-3 branch is taken instead of pure persistence (which would give 142)."
      }
    }
  ]
}