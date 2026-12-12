{
  "directions": [
    {
      "title": "Log-linear trend for short-lag rising phase",
      "hypothesis": "Influenza admissions grow approximately exponentially during the rising phase. A log-linear fit on log(1+y) captures this acceleration, producing higher predictions than the parent's linear blend when growth is rapid and sustained. Expected benefit: reduced under-prediction during steep uptrends across the 28 short-lag origins.",
      "rationale": "The short_lag recent rows show 30, 30, 70, 130, 89, 142 — values roughly doubling every 2–3 weeks, a pattern consistent with exponential growth that a linear fit on raw values systematically underestimates at the target horizon.",
      "implementation_instructions": "Replace the short-lag branch (lag_days <= 28) as follows: (1) Take the last min(6, n) observations. (2) Compute x = day-offsets from first date in window, y = admissions. (3) If any y <= 0, fall back to the parent's linear-trend logic unchanged. (4) Otherwise fit log(1+y) vs x via np.polyfit(x, log(1+y), 1). If slope_log > 0: pred_exp = exp(intercept_log + slope_log * x_target) - 1, clamped to [0, inf]. Compute R2 of the log-linear fit. Blend weight w = 0.3 + 0.4 * R2 (so w ranges 0.3–0.7, favoring the exponential prediction when fit is good). prediction = w * pred_exp + (1-w) * last_value. If slope_log <= 0: prediction = last_value (same as parent). (5) Fallback: if polyfit raises or produces non-finite values, use last_value. All other logic (long-lag branch, clamping, output) remains identical to the parent.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Log-linear slope is positive and R2 > 0.7, so the blended prediction exceeds 190 (parent's linear blend yields ~164), confirming the exponential model captures the visible doubling pattern."
      }
    },
    {
      "title": "Seasonal peak ratio scaling for long lag",
      "hypothesis": "Flu season intensity shows partial year-to-year persistence. Scaling the prior-year target-week value by the ratio of the most recent season's peak to the prior season's peak adjusts for inter-season intensity changes, improving the 7 long-lag origins where a single prior-year point ignores seasonal magnitude shifts.",
      "rationale": "The long_lag case has target_end_date 2024-11-16 with last observation 2024-04-27 (value 151, end-of-season). The prior-year value 2023-11-18 is 360, but if the 2023-24 season peaked higher or lower than 2022-23, the raw prior-year value is miscalibrated.",
      "implementation_instructions": "Replace the long-lag branch (lag_days > 28) as follows: (1) Identify the most recent flu season in history: scan from the last date backward, find the contiguous block where admissions > baseline (baseline = 10th percentile of all values, or 50 if n < 20). The peak of this block is current_peak. (2) Identify the prior season: continue scanning backward past the gap (any gap > 42 days marks a season boundary). The peak of that block is prior_peak. (3) If both peaks are found and prior_peak > 0: ratio = current_peak / prior_peak, clamped to [0.5, 2.0]. (4) Find the prior-year target-week observation as the parent does (nearest to target_end_date - 364d within 7 days). (5) If found: prediction = prior_year_value * ratio. (6) Fallbacks: if prior-year value not found within 7 days, use median * ratio. If peaks cannot be determined (e.g., insufficient history), use the parent's original logic (prior-year value or median). All other code remains unchanged.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "The prior-year value 360 (2023-11-18) is found within 7 days of the 364-day target. The 2023-24 season peak and 2022-23 season peak are both identifiable from the 83-row history, so the ratio branch executes and prediction = 360 * clamped_ratio, which differs from the parent's unadjusted 360 unless the ratio is exactly 1.0."
      }
    }
  ]
}