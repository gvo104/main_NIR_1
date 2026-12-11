{
  "directions": [
    {
      "title": "Two-week recency-prior shrinkage",
      "hypothesis": "The parent multiplies the prior-year target by a 12-week ratio, which can extrapolate far outside the range of available evidence. A weighted average of a two-week recent level and the prior-year same-week value should lower MAE by preserving the current season level at 14-day lead and by damping unadjusted prior-year values at 161-203-day lead; expected when the current season is weaker or stronger than the prior year.",
      "rationale": "long_lag supplies recent 2024-04-27=151 and prior-year 2023-11-18=360 for a 203-day gap, so a recent anchor can prevent an unadjusted prior-year winter value from dominating; the ancestor MAE worsening from 516.0 to 797.0 supports avoiding the parent ratio.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates and sort by date. Create ./working. If no rows, write prediction 0. Let last_date be the last row and lag_days=(target_end_date-last_date).days. recent_level=median of the last min(2,n) admissions. prior_date=target_end_date-364 days; prior_level=admissions of the nearest row within 14 days of prior_date; if no such row, prior_level=recent_level. w=0.9 if lag_days<=28 else 0.7. prediction=w*recent_level+(1-w)*prior_level. If recent_level is unavailable, write 0. Clamp to finite nonnegative and write {\"prediction\": prediction} to ./working/prediction.json. Required inputs are the two released files only. No division is used; zero prior values are handled by blending, and missing prior falls back to recent_level.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-20",
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "lag_days=203 selects w=0.7; recent_level=median(2024-04-20=154,2024-04-27=151)=152.5; prior_level=2023-11-18=360; prediction=0.7*152.5+0.3*360=214.75."
      }
    },
    {
      "title": "Horizon-matched LightGBM lag-calendar model",
      "hypothesis": "A supervised model can condition on the actual forecast lag, day-of-year, recent rolling levels, and prior-year same-week values, using both 14-day and 161-203-day training examples. Expected effect: better calibration across the 28 short and 7 long origins than a single ratio, especially when season intensity changes; if training examples for the current lag are insufficient, fallback to robust recent median.",
      "rationale": "The released origins contain 28 with 14-day lag and 7 with 161-203-day lag, and short_lag/long_lag show different available rows (2024-11-09=142 vs 2024-04-27=151), so a model should explicitly use lag_days and recent features.",
      "implementation_instructions": "Read task/history; sort. Create ./working. Define H_short=[14] and H_long=list(range(140,211,7)); choose H by current lag bucket (<=28 vs >28). Build samples: for each historical target date t and h in H with at least 14 rows <= t-h, cutoff=t-h and use only rows <= cutoff; y=admissions at t. Features: lag_days=h; last1,last2,median3,median8,median12 of rows <=cutoff (missing replaced by overall median of rows <=cutoff, else 0); day_of_year, week, year of t; prior1=nearest row to t-364 within 14d among rows <=cutoff, missing=0; prior2=nearest to t-728 within 14d, missing=0. These features match the forecast horizon because they use only data available at simulated issue date t-h and encode h. If fewer than 30 samples, add all H; if still <10, skip model. Fit LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, num_leaves=7, subsample=0.9, colsample_bytree=0.9, random_state=0, n_jobs=1, deterministic=True) or GradientBoostingRegressor if import fails. For target_end_date compute the same features with cutoff=last_date and h=lag_days; prior1=nearest target-364 within 14d. If prediction finite, use max(0,pred); otherwise fallback median of last 3 rows, or 0 if none. Write finite nonnegative prediction to ./working/prediction.json. No ratios are used; zero/missing prior features are safe.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "history_rows=111 and lag_days=14 select the short-horizon LightGBM branch; the forecast feature vector includes last1=142 from 2024-11-09, lag_days=14, and prior1=459 from 2023-11-25; output is finite and nonnegative."
      }
    }
  ]
}