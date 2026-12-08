{
  "directions": [
    {
      "title": "Seasonal Naive (52-week calendar lag)",
      "hypothesis": "The value from the same Saturday 52 weeks prior captures the dominant seasonal level of flu admissions. For the 7 long-lag origins (161-203 days) where the parent's log-linear extrapolation over 23-29 weeks is meaningless, this anchors to the correct season. For short-lag origins it provides a stable seasonal reference competitive with persistence. Expected MAE improvement is concentrated on the 7 long-lag origins where the parent's capped last-observation (from a different season) is far from the true target.",
      "rationale": "The parent (MAE 11319) is nearly 2x worse than the persistence baseline (MAE 6332) because log-linear extrapolation over 29 weeks produces unreliable values that are then capped at the last observation, which for long-lag origins is from a completely different season (e.g., spring value 2337 used to predict a fall target). The calendar_rows confirm that 52-week-prior values exist in history for both fixed cases, making this directly implementable.",
      "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. Compute seasonal_date = target_end_date - 364 days (exactly 52 weeks). 3. Search history for a row where date == seasonal_date. If found, prediction = that row's admissions. 4. If not found, search for the nearest date within ±14 days of seasonal_date. Use the closest match. 5. Fallback: if no observation exists within ±28 days of seasonal_date, compute the mean of all observations whose date falls in the same month ± 1 month as target_end_date (from any year in history). If that set is empty, use the overall mean of all admissions. 6. Ensure prediction is finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18"],
        "expected": "prediction equals 3422, the admissions value at 2023-11-18 which is exactly 364 days (52 weeks) before target_end_date 2024-11-16"
      }
    },
    {
      "title": "Seasonal Ratio with Recency Adjustment",
      "hypothesis": "The ratio of recent admissions to their own 52-week-prior seasonal reference captures whether the current flu season is running stronger or weaker than last year. Multiplying the target's seasonal reference by this ratio (capped at [0.5, 2.0]) adjusts for inter-annual variation. For short-lag origins where the recent period is in the same season, this refines the pure seasonal naive. For long-lag origins where the recent period is in a different season, the ratio is unreliable, so fall back to pure seasonal naive. Expected benefit: captures the signal that the 2024-25 season is tracking ~91% of the 2023-24 season at the same point in the season.",
      "rationale": "In the short_lag case, the last observation (2516 on 2024-11-09) is 91% of its 52-week-prior reference (2776 on 2023-11-11), suggesting the current season is slightly weaker than last year at this point. The target's seasonal reference (4387 on 2023-11-25) adjusted by this ratio gives ~3975, a more nuanced prediction than either pure seasonal (4387) or persistence (2516). The parent's log-linear fit would extrapolate the rapid recent rise and overshoot significantly.",
      "implementation_instructions": "1. Read inputs, parse target_end_date. 2. Compute seasonal_target_date = target_end_date - 364 days. Find its value in history (search ±14 days if exact date missing). Call it S_target. 3. Get last_obs_date and last_obs_value from history. 4. Compute h = (target_end_date - last_obs_date).days / 7.0. 5. If h <= 4 (short-lag): compute seasonal_recent_date = last_obs_date - 364 days. Find its value in history (±14 days). Call it S_recent. If S_recent > 0: ratio = last_obs_value / S_recent; clamp ratio to [0.5, 2.0]; prediction = S_target * ratio. If S_recent is 0 or not found: prediction = S_target. 6. If h > 4 (long-lag): prediction = S_target (pure seasonal naive, since the recent period is in a different season and the ratio is uninformative). 7. Fallback: if S_target cannot be found (no observation within ±28 days of seasonal_target_date), use the mean of all observations in the same month ± 1 month as target_end_date. If that is empty, use overall mean. 8. Ensure finite and nonnegative. Write to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2023-11-11"],
        "expected": "prediction is approximately 4387 * (2516/2776) ≈ 3975, within the range [3500, 4500]; the branch taken is short-lag ratio adjustment (h=2 ≤ 4)"
      }
    }
  ]
}