{
  "directions": [
    {
      "title": "Short-lag Holt trend with seasonal anchor",
      "hypothesis": "Twenty-eight of 35 origins have a 14-day lag. The parent OLS trend treats all six recent weeks equally, which can underweight sharp recent increases. A Holt exponential trend weights later observations more heavily and is expected to reduce short-lag MAE when admissions are rising, while the 50 percent blend with the prior-year target anchor preserves stability on flat weeks.",
      "rationale": "In the supplied short_lag case, recent rows rise from 101 on 2024-11-02 to 347 on 2024-11-09, while the parent OLS window also contains 17 on 2024-10-12 and 135 on 2024-10-19, so the latest move is not given maximum weight.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date; align to target_end_date. If history is empty write 0; if one row write that value. Compute last_obs and lag_days. Find seasonal anchor nearest target_end_date minus 364 days within 21 days; if missing set anchor=None. For lag_days <= 28, replace the parent OLS step with Holt exponential smoothing on the last m=min(12,n) rows using alpha=0.4 and beta=0.2. Initialize level to first value and trend to second minus first (0 if m<2). For each later row update level and trend. Set h=max(0, round(lag_days/7)); if h=0 set trend_forecast=level, otherwise trend_forecast=level+h*trend. If trend_forecast is nonfinite or negative, replace it with max(0, level) and if level is nonfinite use last_obs. If anchor is None forecast=trend_forecast; otherwise forecast=0.5*trend_forecast+0.5*anchor. For lag_days > 28, retain the parent long-lag code unchanged. Fallback: with fewer than 3 rows use 0.8*last_obs+0.2*anchor when anchor exists, else last_obs. No zero denominators occur; if any intermediate value is nonfinite use the corresponding fallback. Clip final to finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2023-11-25"
        ],
        "expected": "lag_days=14 selects the short-lag Holt branch; last observation is 2024-11-09 with 347 and seasonal anchor is 2023-11-25 with 701, gap 1 day; prediction is finite nonnegative."
      }
    },
    {
      "title": "Guarded four-week long-lag YoY scaling",
      "hypothesis": "The seven 161-203-day origins forecast months after the last release. The parent ratio uses one current week and one prior week, which is unstable when the prior denominator is low. Use a four-week ratio only when the point ratio is not extreme; otherwise fall back to the parent 0.2/0.8 blend. This should reduce long-lag variance and MAE on origins where spring weeks produce noisy YoY ratios.",
      "rationale": "The supplied long_lag case has last observation 266 on 2024-04-27 and prior-year reference 137 on 2023-04-29, giving a point ratio of about 1.94, while the target anchor is 652 on 2023-11-18; the point ratio is extreme because of the small spring denominator.",
      "implementation_instructions": "Read and sort inputs; handle empty and single-row cases as in parent. Compute lag_days. For lag_days <= 28 retain the parent short-lag logic unchanged. For lag_days > 28: find target anchor a nearest target_end_date minus 364 days within 21 days; if missing, forecast=last_obs and write. Find prior_last nearest last_obs_date minus 364 days within 21 days. If prior_last is missing, nonfinite, or <=0, set point_ratio=1. Otherwise point_ratio=last_obs/prior_last. If point_ratio is nonfinite, missing, or outside [0.67,1.5], use the parent fixed long-lag blend forecast=0.2*last_obs+0.8*a. If point_ratio is inside the guard, compute current_mean as the mean of the last up to 4 rows ending at last_obs. For each date in that current window find the nearest row to date minus 364 days within 21 days and collect admissions. If fewer than one prior value is found or prior_mean <=0 or nonfinite, use the fixed blend. Otherwise ratio=current_mean/prior_mean, clip to [0.67,1.5], set shrunk=1+(ratio-1)/3, and forecast=0.2*last_obs+0.8*shrunk*a. Fallbacks: zero prior denominator gives ratio=1 or fixed blend as stated; missing anchor gives last_obs; nonfinite values give last_obs or fixed blend. Clip final to finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "lag_days=203 selects the long-lag branch; point ratio 266/137=1.94 exceeds 1.5, so the guard uses the fixed blend 0.2*266+0.8*652=574.8, finite nonnegative."
      }
    }
  ]
}