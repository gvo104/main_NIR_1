{
  "directions": [
    {
      "title": "Short-lag Holt-Winters with parent seasonal-naive fallback",
      "hypothesis": "For targets within 21 days of the last released week, Holt-Winters additive seasonal uses the current level/trend and the learned 52-week seasonal phase. Expected effect: lower MAE on the 28 short-lag origins, while keeping the parent's YoY seasonal estimate for long-lag origins.",
      "rationale": "Ancestor n007 Holt-Winters has aggregate MAE 252.94, below parent n035 at 434.23, and short_lag has 111 rows ending 2024-11-09 with target 2024-11-23, a 14-day horizon.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date; sort by date and deduplicate; if empty write 0.0. Let last_date=max(date), horizon_days=(target_end_date-last_date).days. If horizon_days<=0, output last value. If horizon_days<=21, build a complete 7-day grid from first to last, reindex admissions, linear-interpolate missing, ffill, clip at 0; if n_obs>=105 fit ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated') and take forecast(steps)[-1] with steps=horizon_days//7, otherwise fit trend='add' with damped_trend=True; if fitting fails use last value. If horizon_days>21, use the parent's multi-week YoY seasonal naive: target_ly=target_end_date-364 days, anchor nearest date within 7 days; for the last min(4,n_obs) rows compute ly_date=obs_date-364, find nearest within 7 days, keep ratio=obs/ly only when ly>0; scale=mean(kept ratios) or 1.0; forecast=anchor*scale; if anchor missing use the damped-trend fallback. Clamp to 0 and write a finite nonnegative prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2024-10-26"
        ],
        "expected": "horizon_days from 2024-11-09 to 2024-11-23 is 14 and steps=2, so the Holt-Winters branch is taken; recent inputs include 34 on 2024-11-09, 27 on 2024-11-02, and 12 on 2024-10-26, and output is finite nonnegative."
      }
    },
    {
      "title": "Latest single YoY ratio seasonal naive",
      "hypothesis": "Using the latest valid observation-to-previous-year-week ratio instead of the parent's 4-week mean preserves the most current seasonal-intensity signal and avoids tail-decline averaging. Expected effect: lower MAE, especially at the 161-203-day lag origins.",
      "rationale": "Parent n035 has MAE 434.23, worse than n016's 308.50, and long_lag supplies exact rows 2024-04-27=86, 2023-04-29=19, and target anchor 2023-11-18=72.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date; sort by date and deduplicate; if empty write 0.0. target_ly=target_end_date-364 days; anchor=nearest history date to target_ly within 7 days. If anchor is None, build a complete 7-day grid from first to last, interpolate, ffill, clip at 0, fit ExponentialSmoothing(trend='add', damped_trend=True) and forecast horizon_days//7 steps; if that fails use last value or 0. Otherwise scan history from latest to earliest: ly_date=obs_date-364 days, nearest within 7 days; if found and previous-year value>0 set scale=obs/previous-year and stop. If no valid ratio, scale=1.0. forecast=anchor*scale. Clamp to 0 and replace nonfinite with 0. Write prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "target_ly 2023-11-18 selects anchor 72; latest valid ratio is 86/19, so prediction equals 72*86/19 = 325.89473684210526."
      }
    }
  ]
}