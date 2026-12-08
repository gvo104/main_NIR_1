{
  "directions": [
    {
      "title": "Replace season-intensity ratio with persistence for long-lag",
      "hypothesis": "The season-intensity ratio computed from winter/spring observations does not generalize to fall targets and adds ~3374 points of average error per long-lag origin versus pure persistence. Reverting the long-lag branch to the last observed value should recover the n000-level MAE of approximately 6333, improving the overall score by roughly 675 points.",
      "rationale": "n000 (pure persistence, MAE 6332.71) outperforms the parent n029 (persistence short + ratio long, MAE 7007.51) by 674.8 points. Since both use identical persistence logic for the 28 short-lag origins, the entire difference comes from the 7 long-lag origins where the ratio scaling introduces large errors. The ratio is computed from the last 12 observations (winter/spring tail) but applied to a fall target, a seasonal mismatch that the data confirms is harmful.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days = (target_end_date - last_date).days. If n_rows == 0, prediction = 0.0. Otherwise, prediction = float(df['admissions'].iloc[-1]) regardless of target_lag_days. This is a single-branch persistence model. No ratio computation, no annual analogue lookup, no clipping needed. Fallback: if n_rows == 0, output 0.0. Ensure prediction is finite and nonnegative before writing to ./working/prediction.json as {\"prediction\": number}.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "Prediction equals 2337 (the last observed value on 2024-04-27), not the ratio-scaled annual analogue which the parent would compute as approximately 3422 * ratio."
      }
    },
    {
      "title": "Exponentially weighted last-two persistence for short-lag",
      "hypothesis": "During the flu ramp-up, the last single weekly observation carries high variance relative to the underlying trend. A 0.7/0.3 exponential blend of the last two values reduces single-week noise while retaining 70% recency weight, expected to reduce MAE on the 28 short-lag origins by a small margin (roughly 10-50 points) in periods of high week-to-week volatility.",
      "rationale": "The short_lag case shows the last two values are 2516 (2024-11-09) and 1440 (2024-11-02), a 75% week-over-week jump typical of early-season volatility. The parent's pure last-value forecast (2516) may overshoot if the jump was partly noise. The 0.7/0.3 blend gives 2193, a more central estimate. The parent's n005 experiment showed that fitting a line to 4-6 points adds noise, but a two-point blend is a minimal smoothing that preserves the recency bias that made persistence superior to the trend.",
      "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days = (target_end_date - last_date).days. If n_rows == 0, prediction = 0.0. If target_lag_days <= 14 and n_rows >= 2: prediction = 0.7 * float(df['admissions'].iloc[-1]) + 0.3 * float(df['admissions'].iloc[-2]). If n_rows == 1 or target_lag_days > 14: prediction = float(df['admissions'].iloc[-1]) (pure persistence fallback). Ensure prediction is finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "Prediction equals 0.7*2516 + 0.3*1440 = 2193.2, taking the short-lag weighted branch since target_lag_days=14 and n_rows=111 >= 2."
      }
    }
  ]
}