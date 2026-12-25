{
  "directions": [
    {
      "title": "Hybrid short-lag Holt-Winters with guarded YoY ratio",
      "hypothesis": "At 7-21 day lags, the latest value plus prior-year same-gap ratio is responsive but noisy, while Holt-Winters fitted seasonal state is more stable. A 75/25 blend of Holt-Winters and the parent's YoY ratio prediction should reduce large short-lag errors while retaining responsiveness when the current season deviates from the prior year.",
      "rationale": "The parent's aggregate MAE 509.68 is worse than ancestor n009's Holt-Winters MAE 436.27, and n044 changed the primary mechanism for the 28 short-lag origins, so the pure YoY replacement is the plausible source of stagnation.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv, sort by date, keep date <= issue_date, and compute target_lag_days from last_date to target_end_date. If 7 <= target_lag_days <= 21: compute HW forecast with statsmodels ExponentialSmoothing(y, trend='add', damped_trend=True, seasonal='add', seasonal_periods=52, initialization_method='estimated') for max(1, round(target_lag_days/7)) weeks when n >= 104, then hw=max(0, forecast[-1]) if finite. Compute ratio_pred as in parent: v_last=y[-1], v_pt closest to target_end_date-364d within 21d, v_pl closest to last_date-364d within 21d; if v_pl > 0 use v_last*clip(v_pt/v_pl,0.5,3.0), else if v_pt > 0 use v_pt. If both hw and ratio_pred are finite, prediction=0.75*hw+0.25*ratio_pred; if one is finite, use it; otherwise use multi-year seasonal lookup then overall mean. Clip to finite nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "The 14-day hybrid branch is taken; the YoY component is 142*(459/231)=282.16, and the final prediction is 0.75*Holt-Winters_forecast + 0.25*282.16 after clipping."
      }
    },
    {
      "title": "Long-lag spring-to-winter seasonal transfer",
      "hypothesis": "For 100+ day lags, the last observation is spring and the target is winter. Using the current last value scaled by the prior-year spring-to-winter transition, v_last * v_pt / v_pl with clipping, uses the current-season level and prior seasonal shape that the parent lookup discards, and should improve long-lag forecasts when the current spring differs from the prior spring.",
      "rationale": "The long_lag case supplies 2024-04-27=151, 2023-04-29=26, and 2023-11-18=360, showing a large current-versus-prior spring difference and a prior seasonal transition available for a 203-day forecast.",
      "implementation_instructions": "Read the same inputs. For target_lag_days >= 100: if n >= 104, first try the parent Holt-Winters fallback; if HW is unavailable or n < 104, compute transfer prediction: v_last=y[-1], v_pt closest to target_end_date-364d within 21d, v_pl closest to last_date-364d within 21d. If v_last > 0, v_pt is finite, and v_pl > 0, prediction = v_last * clip(v_pt/v_pl, 0.25, 3.0). If v_pl <= 0, v_last <= 0, either lookup is missing, or the result is not finite, fall back to the parent multi_year_seasonal_lookup, then to the overall mean. Retain the parent short-lag branch and final nonnegative finite clipping.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "The 203-day/n=83 branch uses v_pt=360 and v_pl=26; 360/26 exceeds 3.0, so the prediction is 151*3.0=453.0."
      }
    }
  ]
}