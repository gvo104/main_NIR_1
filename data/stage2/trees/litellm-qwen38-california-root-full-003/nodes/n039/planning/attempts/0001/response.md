{
  "directions": [
    {
      "title": "Short-lag latest-observation persistence",
      "hypothesis": "For target_lag_days <= 28, the latest released weekly admission is the strongest short-horizon signal because admissions are highly autocorrelated and the recent level can change rapidly. Replacing the 4-week mean with the last observation should reduce error on the 28 short-lag validation origins and lower aggregate MAE.",
      "rationale": "The fixed short_lag case has last row 2024-11-09=142 while the parent's 4-week mean of 70, 130, 89, and 142 is 107.75, and ancestor n008 has lower aggregate MAE 516.03 than the parent's 864.22.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If n == 0, write 0. Compute last_date = dates[-1] and target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 28, prediction = admissions[-1]. If target_lag_days > 28, use the parent harmonic: with t = 0..n-1 fit least squares to X = [1, sin(2*pi*t/52), cos(2*pi*t/52), sin(4*pi*t/52), cos(4*pi*t/52)] using only released rows, then predict at t_target = (target_end_date - dates[0]).days/7. If n < 10 or prediction is non-finite, fall back to the nearest date to target_end_date - 364 days; if that nearest gap > 14, use the mean of rows in the target month of target_year - 1; if no rows in that month, use the overall mean; if n == 0, use 0. Clip to nonnegative and ensure finite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09"
        ],
        "expected": "target_lag_days from 2024-11-09 to 2024-11-23 is 14, so the <=28 branch fires and prediction equals the 2024-11-09 admissions value 142."
      }
    },
    {
      "title": "Long-lag 52-week calendar seasonal analog",
      "hypothesis": "For target_lag_days > 28, recent spring admissions are stale and the relevant signal is the same calendar week from the previous flu season. Using a 52-week seasonal analog should reduce error on the 7 long-lag origins by directly using last year's same-week level rather than a smooth harmonic average.",
      "rationale": "The fixed long_lag case contains calendar row 2023-11-18=360, exactly 364 days before target_end_date 2024-11-16, while the parent's long branch primarily uses a harmonic fit on all 83 rows and only uses the seasonal analog as a fallback.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If n == 0, write 0. Compute last_date = dates[-1] and target_lag_days = (target_end_date - last_date).days. If target_lag_days > 28, set analog_date = target_end_date - 364 days and choose the history date with minimum absolute day difference to analog_date. If that gap <= 14 days, prediction = admissions at that date. Otherwise use the mean of rows whose date month equals target_end_date.month and year equals target_end_date.year - 1; if that mask count is 0, use the overall mean; if n == 0, use 0. If target_lag_days <= 28, use the parent short-lag rule: prediction = mean of the last min(4, n) observations. Clip to nonnegative and ensure finite.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "last observation 2024-04-27 gives target_lag_days=203 > 28; the nearest date to 2024-11-16 minus 364 days is 2023-11-18, so prediction equals 360."
      }
    }
  ]
}