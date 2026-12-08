{
  "data_analysis": "Both histories show a strong annual cycle: summer trough (~300-900), autumn rise, Dec-Jan peak (19k-27k), spring decline. Short_lag (14-day horizon) has 6 recent points in sharp exponential ascent (287→2516, ~2.5×/wk); last obs is 14 days before target. Long_lag (203-day horizon) ends at spring decline (2337 on 2024-04-27), requiring a 7-month projection into next season onset. 28/35 origins are short_lag, 7 are long_lag. Observed: seasonal shape is remarkably stable across the two issue dates (peaks within 5%). Hypotheses: (1) year-over-year amplitude is similar (untested—only 2 seasons visible); (2) exponential trend in the rise phase persists for 2 more weeks; (3) seasonal indices computed from 2+ years generalize. The two histories differ slightly in values (different vintages) but share the same seasonal skeleton.",
  "directions": [
    {
      "title": "Annual Analogue (52-week offset)",
      "hypothesis": "The value at the same calendar position last year is a strong predictor of the target, because the seasonal cycle repeats with similar amplitude year to year. Expected to be most reliable in the long_lag regime where no recent momentum data exists.",
      "rationale": "In long_lag, target 2024-11-16 maps to 2023-11-18 (3422); in short_lag, target 2024-11-23 maps to 2023-11-25 (4387). Both are well within the available history and represent the same phase of the seasonal rise.",
      "implementation_instructions": "Compute target_minus_52 = target_end_date - 364 days. Find the row in history.csv whose date is closest to target_minus_52 (within ±10 days preferred). Output that admissions value. Calendar alignment: use exact date arithmetic (364 days = 52 weeks, preserving day-of-week). Minimum data: at least 55 rows to guarantee a same-period-last-year observation exists. Fallback: if no observation within ±14 days of target_minus_52, use the closest available date. If history has fewer than 55 rows, use the median of all observations as a flat seasonal estimate. For long_lag specifically this is the primary signal; for short_lag it serves as a sanity anchor. The formula is simply: prediction = admissions[argmin |date_i - (target_end_date - 364d)|].",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2024-04-27"],
        "expected": "target_end_date=2024-11-16, minus 364d = 2023-11-18. History contains 2023-11-18 with admissions=3422. Prediction should be exactly 3422. The last observation 2024-04-27 (2337) is 203 days before target, confirming long_lag regime where no recent trend is available."
      }
    },
    {
      "title": "Log-linear Trend Extrapolation",
      "hypothesis": "During the autumn rise phase, admissions grow approximately exponentially. Fitting a log-linear trend to the most recent 8 observations and projecting 1-2 weeks forward captures the momentum. Expected to excel in the short_lag regime (14-day horizon) where the trend is well-determined.",
      "rationale": "In short_lag, the last 8 values (293, 223, 287, 261, 548, 1070, 1440, 2516) show a clear log-linear ascent with slope ≈ 0.35/week. Projecting 2 weeks gives exp(7.83 + 2×0.35) ≈ 5200, consistent with the seasonal trajectory toward the December peak.",
      "implementation_instructions": "Take the last N=min(8, len(history)) observations. Let t=0,1,...,N-1 be week indices. Fit OLS: log(y_i) = a + b*t. Compute h = (target_end_date - last_obs_date).days / 7 (number of weeks to project). Prediction = exp(a + b*(N-1+h)). Minimum data: at least 4 observations with positive values. Fallback: if N<4 or any y_i<=0, output the last observation value (flat forecast). If the fitted slope b<0 (declining trend) and h>4, cap the prediction at the last observation value to avoid extrapolating a decline too far. For long_lag (h>4 weeks), this model is unreliable—use it only as a lower-bound check; the annual analogue should dominate. Calendar alignment: h is computed from actual date difference, not row count, to handle any gaps.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"],
        "expected": "Last 8 obs end at 2024-11-09 (2516). Target 2024-11-23 is h=2 weeks out. Log-linear fit on last 8 gives b≈0.346, intercept at t=7 gives log(2516)=7.83. Project: exp(7.83+2*0.346)=exp(8.52)≈5000. Prediction should be in range [4000, 6000], reflecting continued exponential rise toward the seasonal peak."
      }
    },
    {
      "title": "Multiplicative Seasonal Index with Level Estimation",
      "hypothesis": "The seasonal shape (relative weekly pattern within the year) is stable across years, but the overall level varies. By estimating seasonal indices from all available data and multiplying by an independent level estimate, we capture both the shape and the current magnitude. Expected to work in both lag regimes, with the level estimation method adapting to data availability.",
      "rationale": "The two released histories (different issue dates) show nearly identical seasonal shapes—peaks within 5% of each other, troughs within 10%. This supports the assumption that seasonal indices are stable. In short_lag, the level can be estimated from recent data; in long_lag, from the last year's level at the same seasonal position.",
      "implementation_instructions": "Step 1: Compute a centered 4-week moving average (or 52-week if available) to detrend. Step 2: Compute ratio-to-moving-average for each observation; group by ISO week number; average within each week to get seasonal indices (normalize so their mean=1). Step 3: Estimate level. For short_lag (h≤4): level = geometric mean of last 4 observations divided by their seasonal index (deseasonalize). For long_lag (h>4): level = last year's value at the same ISO week divided by its seasonal index (i.e., last year's deseasonalized level). Step 4: prediction = level × seasonal_index[ISO_week(target_end_date)]. Minimum data: 104+ rows for reliable indices (2 full years); fallback to 52+ rows with a single-year index. If fewer than 52 rows, use a fixed seasonal template: assign indices based on a standard flu curve (trough=1.0 in weeks 26-32, rising to peak=1.0 in weeks 5-7, with linear interpolation). Calendar alignment: use ISO week number of target_end_date. The seasonal index for late November (ISO week 47-48) is approximately 1.5-2.0× the annual mean in both histories.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-02", "2024-11-09", "2023-11-25"],
        "expected": "ISO week of 2024-11-23 is week 47. Seasonal index for week 47 ≈ 4387/(annual_mean) where annual_mean≈5500, giving index≈0.80. Level from last 4 obs (1070,1440,2516 and one more) deseasonalized ≈ 2000-3000. Prediction = level × 0.80 ≈ 1600-2400. Cross-check: 2023-11-25 (week 47) was 4387; if level is similar, prediction should be 3000-5000. The method should produce a value between 2000 and 5000."
      }
    }
  ]
}