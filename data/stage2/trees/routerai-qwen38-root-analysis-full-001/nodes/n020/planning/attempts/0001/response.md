{
  "directions": [
    {
      "title": "Multi-week window seasonal ratio",
      "hypothesis": "Using the mean of the last 2 weeks as the current level and the mean of the 2 nearest prior-year weeks as the reference level reduces single-week noise in the scale factor, yielding a more stable ratio and lower MAE on the 28 short-lag origins where one anomalous week can distort the single-point ratio.",
      "rationale": "In the short_lag case, the last two weeks are 1440 and 2516 (mean 1978) versus the single last value 2516. The prior-year reference 2023-11-11 is 2776; the preceding week (~2023-11-04) is in the 111-row history. Averaging over 2 weeks smooths the ratio from 2516/2776=0.906 toward a value less sensitive to one week's spike or dip.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter to date <= min(issue_date, target_end_date). Sort by date. 2. If no valid rows, write 0.0. 3. Compute lag_days = (target_end_date - last_date).days. 4. Helper nearest_value(dates, values, target_date, max_gap_days=14) as in parent. 5. Helper window_mean(dates, values, center_date, window=2, max_gap_days=14): find the `window` observations closest to center_date (within max_gap_days), return their mean; if fewer than 1 found return None. 6. If lag_days <= 28 (short-lag branch): a. target_prior = target_end_date - 364d; ref_prior = last_date - 364d. b. tp = nearest_value(dates, values, target_prior, 14). c. cur_mean = window_mean(dates, values, last_date, window=2). d. ref_mean = window_mean(dates, values, ref_prior, window=2). e. If tp is not None, cur_mean is not None, ref_mean is not None, ref_mean > 0: scale = clip(cur_mean / ref_mean, 0.25, 4.0); pred = tp * scale. f. Else: pred = tp if tp is not None else last_val. 7. If lag_days > 28 (long-lag branch): pred = nearest_value(dates, values, target_end_date - 364d, 14) or last_val. 8. Clamp >= 0, ensure finite, write round(pred, 2). Fallback: if window_mean returns None for either window, fall back to the parent's single-point ratio.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"],
        "expected": "Prediction enters the short-lag branch (lag_days=14<=28), uses 2-week mean ratio, and yields a value in [3000, 5000]."
      }
    },
    {
      "title": "Damped momentum blend with seasonal ratio",
      "hypothesis": "Blending the parent's seasonal ratio forecast (weight 0.7) with a damped one-step momentum extrapolation (weight 0.3) captures the acceleration visible in the last 2-3 weeks that the single ratio partially misses, reducing under-prediction on rapidly rising origins while the 0.7 weight on the seasonal component guards against over-extrapolation on declining origins.",
      "rationale": "In the short_lag case the last three weeks show strong acceleration (1070, 1440, 2516; week-over-week ratios 1.35 then 1.75). The parent's scale 2516/2776=0.906 applied to tp=4387 gives ~3976, which may under-predict if the current season continues to outpace last year's trajectory. A damped momentum term (damping 0.5 on the most recent growth rate) adds a modest upward correction.",
      "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter and sort. 2. If no valid rows, write 0.0. 3. Compute lag_days. 4. nearest_value helper as in parent. 5. If lag_days <= 28 (short-lag branch): a. Compute seasonal_pred exactly as parent: tp = nearest_value(target_end_date-364d); rp = nearest_value(last_date-364d); if both found and rp>0: scale=clip(last_val/rp,0.25,4.0); seasonal_pred=tp*scale; else seasonal_pred=tp or last_val. b. Compute momentum_pred: if n>=2: prev_val=values[-2]; growth=last_val/prev_val if prev_val>0 else 1.0; damped_growth=0.5*(growth-1.0); weeks_ahead=lag_days/7.0; momentum_pred=last_val*(1.0+damped_growth)**weeks_ahead. If n<2 or prev_val<=0: momentum_pred=last_val. c. pred=0.7*seasonal_pred+0.3*momentum_pred. 6. If lag_days > 28 (long-lag branch): pred = nearest_value(target_end_date-364d,14) or last_val (same as parent). 7. Clamp >=0, ensure finite, write round(pred,2). Fallback: if any intermediate value is non-finite, use seasonal_pred alone; if seasonal_pred is also non-finite, use last_val.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"],
        "expected": "Enters short-lag branch; seasonal_pred uses tp=4387 and rp=2776 giving ~3976; momentum_pred uses last_val=2516, prev_val=1440, damped_growth=0.375, weeks_ahead=2 giving ~4757; blended pred is in [4000, 4500]."
      }
    }
  ]
}