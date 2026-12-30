{
  "directions": [
    {
      "title": "Ratio-adjusted annual analogue for short-lag",
      "hypothesis": "When flu is in-season and rising, pure persistence underestimates the target because the season is still developing. Scaling the annual analogue by the year-over-year ratio (current_level / last_year_same_time) captures both the seasonal position and the interannual intensity change, yielding a prediction between persistence and the raw analogue.",
      "rationale": "In the short_lag case, recent values show a clear uptrend (2→1→5→12→27→34) while the annual analogue (2023-11-25: 102) represents the seasonal level at the target time. The ratio 34/54≈0.63 indicates this year is milder than last year at the same point, giving a prediction of ~64 that leverages both the current trajectory and the seasonal pattern, rather than ignoring the seasonal context (persistence=34) or ignoring the intensity change (raw analogue=102).",
      "implementation_instructions": "1. Load history.csv and task.json as in parent. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 30: (a) Find the observation nearest to (last_obs_date - 365 days); call its value base_last_year. (b) Find the observation nearest to (target_end_date - 365 days); call its value analogue. (c) If base_last_year >= 10: ratio = last_obs_value / base_last_year; prediction = analogue * ratio. (d) Else (base_last_year < 10, denominator too small): prediction = last_obs_value (fallback to persistence). (e) Cap: prediction = min(prediction, max(last_obs_value, analogue)) to prevent runaway. (f) Floor: prediction = max(prediction, 0.0). 4. If lag_days > 30: use the windowed annual analogue (average of all observations within ±14 days of target_end_date - 365; fallback to nearest single observation if window is empty; fallback to 0 if no history). 5. Ensure finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "prediction = 102 * (34/54) ≈ 64.2, which is strictly greater than persistence (34) and strictly less than the raw annual analogue (102)"
      }
    },
    {
      "title": "Windowed annual analogue for long-lag",
      "hypothesis": "A single annual analogue point is noisy and may fall on a rising or falling edge of the seasonal curve. Averaging all observations within ±14 days of (target_end_date - 365) reduces variance and better represents the true seasonal level at that time of year, especially when the season is in transition.",
      "rationale": "In the long_lag case, target-365 = 2023-11-16. The parent picks the single nearest point (2023-11-18: 72), but the surrounding weeks show the season was rising (2023-11-11: 54, 2023-11-18: 72, 2023-11-25: 102 per the broader history). A window average of ~76 better represents the mid-November level than the single point 72, and is more robust to which exact Saturday falls closest to the analogue date.",
      "implementation_instructions": "1. Load history.csv and task.json as in parent. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days > 30: (a) Compute analogue_target = target_end_date - Timedelta(days=365). (b) Find all rows where |date - analogue_target| <= 14 days. (c) If count >= 1: prediction = mean of their admissions values. (d) If count == 0: fall back to the single nearest observation to analogue_target (parent behavior). (e) If history is empty: prediction = 0. 4. If lag_days <= 30: use the ratio-adjusted annual analogue from Direction 1 (or persistence if prerequisites unavailable). 5. Ensure finite and nonnegative. Write to ./working/prediction.json. Fallback for zero denominators or empty windows: use 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18"],
        "expected": "prediction is the mean of all observations with dates in [2023-11-02, 2023-11-30]; this window includes 2023-11-18 (value 72) and the result should be in range [54, 102], differing from the parent's single-point value of 72"
      }
    }
  ]
}