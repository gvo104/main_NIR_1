{
  "directions": [
    {
      "title": "Short-lag linear-trend plus seasonal-ratio blend",
      "hypothesis": "The ancestor n007 linear 6-week trend had lower aggregate MAE than the parent's log-linear short branch, and the fixed short_lag input also provides prior-year seasonal dates. Averaging a linear trend candidate with a prior-year target scaled by the latest same-week ratio should capture both within-season momentum and inter-season intensity; expected lower MAE on 14-day origins when the seasonal ratio is moderate, with fallback to the linear trend if seasonal data are missing or the ratio is outside 0.5-2.0.",
      "rationale": "short_lag has 2024-11-09=142, prior-year target 2023-11-25=459, and prior-year same-week 2023-11-11=231, a moderate ratio 142/231 available at forecast time that the parent short branch discards.",
      "implementation_instructions": "Read task.json and history.csv, sort by date. If history is empty, prediction=0. Compute lag_days from last observation to target_end_date. If lag_days <= 28: (1) Trend candidate: use the last min(6,n) rows; if at least 3 rows, fit a linear least-squares line of admissions versus days since first row. If slope > 0 and coefficients finite, extrapolate to target_end_date, clamp at 0, compute R2 on the window (R2=1 if total SS is 0), set w=0.3+0.4*max(0,min(1,R2)), trend=w*extrapolation+(1-w)*last_value; otherwise trend=last_value. (2) Seasonal candidate: find the nearest history date to target_end_date-364d within 7d as base, using earliest date on ties; find nearest date to last_date-364d within 14d as prior_same. If both exist, prior_same value > 0, ratio=last_value/prior_same is finite, and 0.5 <= ratio <= 2.0, seasonal=base*ratio; otherwise seasonal=None. (3) If seasonal finite, prediction=0.5*seasonal+0.5*trend; otherwise prediction=trend. If lag_days > 28, keep the parent long-lag branch unchanged. Fallbacks: missing base/prior_same or zero denominator use trend; nonfinite values use last_value or 0. Clamp to [0,inf], replace nonfinite with 0, write JSON. Deterministic, O(n), no network.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "Enters short_lag blend: seasonal component uses base 459 (2023-11-25) and ratio 142/231 (2024-11-09 vs 2023-11-11), approx 282; linear trend candidate from recent rows has positive slope, so final is 0.5*282+0.5*linear_trend (about 223) and differs from parent."
      }
    },
    {
      "title": "Long-lag bounded season-ratio instead of ratio gate",
      "hypothesis": "For long-lag origins, the latest current-season value relative to the prior-year same week indicates inter-season intensity. The parent discards ratios outside 0.5-2.0 by returning the prior-year base, which can repeat base-only forecasts. Clipping the ratio to [0.5,2.0] and always multiplying the prior-year target base produces a damped, case-specific correction; expected effect is lower MAE on long-lag origins when the current season is substantially stronger or weaker, while the clip limits damage from extreme or noisy ratios.",
      "rationale": "long_lag has base 2023-11-18=360, last 2024-04-27=151, and prior-year same date 2023-04-29=26, ratio about 5.81 outside the parent gate, so the parent falls back to base 360 and discards the signal.",
      "implementation_instructions": "Read task.json and history.csv, sort by date. If history is empty, prediction=0. Compute lag_days from last observation to target_end_date. Keep the parent short-lag branch unchanged for lag_days <= 28. For lag_days > 28: (1) base is the admissions value nearest to target_end_date-364d within 7d, earliest on ties; if none, use the median of all admissions. (2) prior_same is the admissions value nearest to last_date-364d within 14d, earliest on ties. (3) If prior_same exists and prior_same value > 0, ratio=last_value/prior_same; if ratio finite, factor=clip(ratio,0.5,2.0) and prediction=base*factor. If prior_same is missing, zero, or ratio nonfinite, prediction=base. Clamp to [0,inf], replace nonfinite with 0, and write JSON. Deterministic, O(n), no network.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "Enters long_lag bounded-ratio branch: base 360 from 2023-11-18, ratio 151/26 approx 5.81 clipped to 2.0, prediction 720, not the parent base-only 360."
      }
    }
  ]
}