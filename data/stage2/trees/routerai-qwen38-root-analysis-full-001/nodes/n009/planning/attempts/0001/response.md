{
  "directions": [
    {
      "title": "Short-lag seasonal ratio anchor",
      "hypothesis": "For the 28 origins with a 14-day observation-to-target lag, the latest admission level and the prior-year week-over-week change are more reliable than global Holt-Winters parameters. Forecast = last_obs * (prior_year_target / prior_year_ref), using calendar-matched dates; expected to reduce MAE when both prior-year points exist and the recent level is nonzero.",
      "rationale": "Fixed short_lag gives last 2024-11-09=2516, prior-year 2023-11-11=2776, prior-year target 2023-11-25=4387, while the persistence ancestor (MAE 6332) outperformed Holt-Winters (MAE 9213), supporting a date-anchored simple estimator.",
      "implementation_instructions": "Read task.json and history.csv. Keep finite rows with date <= min(issue_date if present else target_end_date, target_end_date); sort by date. If no rows, write 0.0. last_date/last_val = final row; lag_days=(target_end_date-last_date).days. Helper nearest(d): searchsorted on dates, examine neighbors, return value only if abs(closest-d)<=14 days else None. If lag_days <=28: tp=nearest(target_end_date-364 days); rp=nearest(last_date-364 days); if tp is not None and rp is not None and rp>0 and last_val finite: scale=last_val/rp; scale=clip(scale,0.25,4.0); pred=tp*scale; else pred=tp if tp is not None else last_val. If lag_days>28: pred=nearest(target_end_date-364 days) if found else last_val. If pred nonfinite or pred<0, replace with last_val if finite nonnegative else 0.0. Clamp to >=0 and write round(pred,2). Deterministic O(n); zero denominator falls back to seasonal naive or persistence.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Branch lag_days=14<=28; prediction = 2516 * 4387 / 2776, approximately 3976, finite and nonnegative."
      }
    },
    {
      "title": "Lead-time-aware persistence/seasonal switch",
      "hypothesis": "The 14-day-lag origins should use the latest observation as the primary level because recent data is fresh and the persistence ancestor had the best path MAE; the 161-203 day-gap origins should use the prior-year same date because the last observation is from a different season and persistence would be seasonally mismatched. Expected to reduce MAE by removing HW extrapolation for short lags and avoiding cross-season persistence for long lags.",
      "rationale": "Parent uses Holt-Winters when n>=104, including short_lag n=111, while ancestor persistence has MAE 6332 vs parent 9213; long_lag has last 2024-04-27=2337 but target 2024-11-16 has prior-year 2023-11-18=3422 available, supporting a calendar seasonal anchor for the long gap.",
      "implementation_instructions": "Read task.json and history.csv. Keep finite rows with date <= min(issue_date if present else target_end_date, target_end_date); sort by date. If no rows, write 0.0. last_date/last_val = final row; lag_days=(target_end_date-last_date).days. Helper nearest(d,max_gap=14): return value of closest date within max_gap else None. If lag_days <=120: pred=last_val if finite nonnegative else 0. If lag_days>120: tp=nearest(target_end_date-364 days); pred=tp if tp is not None else last_val if finite nonnegative else 0. If pred nonfinite or pred<0, replace with last_val if finite nonnegative else 0.0. Clamp to >=0 and write round(pred,2). Deterministic O(n); missing prior-year anchor falls back to persistence.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "Branch lag_days=203>120; prediction = nearest prior-year target, 2023-11-18 = 3422, not last observation 2337."
      }
    }
  ]
}