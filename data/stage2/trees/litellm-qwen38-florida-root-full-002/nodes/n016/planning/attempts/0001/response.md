{
  "directions": [
    {
      "title": "Current-level scaled prior-year target for short lag",
      "hypothesis": "At 14-day lead times, the prior-year target week gives the seasonal level while the current last observation gives the current season level. Scaling the prior-year target by a damped current/prior-year last-week ratio should reduce repeated stale persistence by making the forecast depend on the specific target week and current season level.",
      "rationale": "short_lag contains 2024-11-09=347, 2023-11-11=462, and 2023-11-25=701, showing the current week is about 25% below the prior-year same week while the prior-year target week is much higher.",
      "implementation_instructions": "Use ./input/history.csv and ./input/task.json. Parse dates, sort by date, and keep finite nonnegative admissions; if empty write 0. Let last_date and last_value be the final row. If target_end_date is not after last_date, use last_value. Compute lag_days = (target_end_date - last_date).days. If lag_days <= 28: find A_t nearest target_end_date - 364 days within 7 days, and A_l nearest last_date - 364 days within 7 days. If A_t is finite and > 0 and A_l is finite and > 0, set ratio = last_value / A_l, clamp ratio to [0.5, 2.0], and prediction = A_t * (1 + 0.5 * (ratio - 1)). If A_l is missing or zero, use A_t if A_t is finite and > 0, otherwise last_value. If A_t is missing or zero, use last_value. If lag_days > 28, retain the parent long branch: use the nearest history date to target_end_date - 365 days within 28 days if finite nonnegative, otherwise last_value. Clip to nonnegative and ensure finite before writing prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2023-11-25",
          "2024-11-09",
          "2023-11-11"
        ],
        "expected": "Short-lag branch: A_t=701 at 2023-11-25, last=347 at 2024-11-09, A_l=462 at 2023-11-11; prediction = 701*(1+0.5*(347/462-1)) ~ 613.75."
      }
    },
    {
      "title": "52-week Holt-Winters for long lag with anchor fallback",
      "hypothesis": "For 161-203 day lead times, a 52-week additive Holt-Winters model uses current level, damped trend, and seasonal state to forecast 23-29 weeks ahead. It should improve long-lag forecasts when the current season level differs from last year and reduce repeated prior-year-only long-lag predictions.",
      "rationale": "long_lag has 83 weekly rows ending 2024-04-27 with target 2024-11-16, so a 29-step 52-week seasonal forecast is feasible; 2024-04-27=266 versus 2023-04-29=137 indicates a current-season level shift.",
      "implementation_instructions": "Use ./input/history.csv and ./input/task.json. Parse dates, sort, and keep finite nonnegative admissions; if empty write 0. Let last_date and last_value be the final row. If target_end_date is not after last_date, use last_value. Compute lag_days. If lag_days <= 28, retain the parent short-lag damped seasonal-ratio persistence. If lag_days > 28, set weeks = max(1, int(round(lag_days / 7))). If at least 52 rows are available, fit ExponentialSmoothing on all released admissions with trend='add', seasonal='add', seasonal_periods=52, dampening_trend=True, initialization_method='estimated', and a deterministic maximum of 100 optimizer iterations; take the final value from forecast(weeks). The fit uses only rows released by issue_date, and weeks aligns the calendar target from the last row. If the fit fails, has fewer than 52 rows, or produces a nonfinite value, fall back to the parent long branch: nearest history date to target_end_date - 365 days within 28 days, using that value if finite nonnegative, otherwise last_value. Clip to nonnegative and write a finite prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "lag_days=203 enters the long-lag ETS branch with a 29-week horizon from 2024-04-27; the fallback path would return the 2023-11-18 value 652, so output is finite nonnegative."
      }
    }
  ]
}