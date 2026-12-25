{
  "directions": [
    {
      "title": "Short-lag seasonal-anomaly correction",
      "hypothesis": "For target_lag_days <= 14 with n >= 104, persistent recent deviations from the same week 52 weeks ago estimate current-season intensity. Adding the median recent 52-week deviation to the last-year target anchor should improve short-lag MAE during onset or offset and reduce repeated forecasts when recent anomalies shift week to week.",
      "rationale": "short_lag shows 2024-11-09=142 versus 2023-11-11=231, a -89 recent paired deviation, while the target-season anchor 2023-11-25 is 459; the parent does not explicitly use that paired anomaly.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Let target_end_date, dates, y, n, last_date, and target_lag_days=(target_end_date-last_date).days. Compute anchor A as the admissions value at the date closest to target_end_date-364d if within 21d. If target_lag_days <= 14 and n >= 104: for the last up to 12 history rows, pair each date d with the closest history date to d-364d within 10d and keep finite deviations y[d]-y[prior]. Set D=median(kept deviations) if any exist, otherwise 0. If A is finite, prediction=A+D; otherwise prediction=median(y[-12:])+D when n>0, else 0. For all other origins: use A if finite, else mean(y) if n>0, else 0. No division is used, so zero denominators are avoided. Clip prediction to >=0 and replace nonfinite values with mean(y) if n>0 else 0. Write ./working/prediction.json as a JSON object containing the prediction number.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short_lag has target_lag_days=14 and n=111, so it takes the seasonal-anomaly branch; anchor A is 459 from 2023-11-25 and the deviation set includes 142-231=-89 from 2024-11-09 versus 2023-11-11, so it writes a finite nonnegative adjusted forecast."
      }
    },
    {
      "title": "Long-lag seasonal uplift from recent level",
      "hypothesis": "For target_lag_days > 14 or n < 104, stale origins should not return a bare last-year target value. Forecasting as recent level plus the median historical uplift from the target season to the same recent anchor week uses available stale level and calendar distance, should reduce repeated long-lag predictions, and may improve MAE when current-season intensity differs from last year.",
      "rationale": "long_lag has last available 2024-04-27=151 alongside 2023-11-18=360 and 2023-04-29=26, so the parent bare seasonal naive would ignore the current spring level relative to the prior spring.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Let target_end_date, dates, y, n, last_date, and target_lag_days=(target_end_date-last_date).days. If target_lag_days <= 14 and n >= 104, retain the parent HW branch: fit ExponentialSmoothing with additive damped trend, additive 52-week seasonality, and estimated initialization; forecast max(1, round(target_lag_days/7)) steps and take the last value. Otherwise: A=closest value to target_end_date-364d within 21d; recent_level=median(last up to 6 y) if n>0 else 0. Build uplifts: for each history date w with abs(w-(target_end_date-364d)) <= 21d, find c closest to w-target_lag_days within 21d; if found append y[w]-y[c]. Set U=median(uplifts) if any exist, otherwise None. If U is finite, prediction=recent_level+U; else if A is finite prediction=A; else mean(y) if n>0 else 0. If HW fails, fall back to A or mean(y). No division is used; if n==0 write 0. Clip prediction to >=0 and replace nonfinite values with mean(y) if n>0 else 0. Write ./working/prediction.json as a JSON object containing the prediction number.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "long_lag has target_lag_days=203 and n=83, so it takes the stale uplift branch; recent_level is based on 2024-04-27=151 and the uplift set includes 360-26=334 from 2023-11-18 versus 2023-04-29, so it writes a finite nonnegative uplift-adjusted forecast, not bare A=360."
      }
    }
  ]
}