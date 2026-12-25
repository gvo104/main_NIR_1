{
  "directions": [
    {
      "title": "Single-point annual analogue revert",
      "hypothesis": "The inverse-distance weighted average over a ±21-day window biases the long-lag forecast toward neighboring weeks in a different phase of the seasonal curve. The single closest observation to the analogue date is a less biased point estimate. Expected to recover ~1.2 MAE on the 7 long-lag origins.",
      "rationale": "n008 (single closest observation for long-lag) scored MAE 349.74 while n019 (weighted multi-point, the parent) scored 350.97 on the same 35 origins, a 1.23 MAE regression attributable to the long-lag component change.",
      "implementation_instructions": "1. Read task.json and history.csv as before. 2. Compute h = max(1, round((target_end_date - last_obs_date).days / 7)). 3. If h <= 4: forecast = last observed admissions (persistence). 4. If h > 4: compute analogue_date = target_end_date - 364 days. Find the single row in history with minimum |date_i - analogue_date|. Set forecast to that row's admissions value. 5. Fallback: if history is empty, forecast = 0. If no rows exist (should not happen given h > 4 implies sufficient history), forecast = 0. 6. Clip: forecast = max(0, forecast). 7. Write to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18"],
        "expected": "forecast equals 123, the admissions value at 2023-11-18, which is the single closest observation to the analogue date (2024-11-16 minus 364 days = 2023-11-18)"
      }
    },
    {
      "title": "Season-strength ratio scaling",
      "hypothesis": "The relative peak intensity of the most recent season versus the prior season provides a multiplicative adjustment to the annual analogue. If the current season peaked higher than last year, the upcoming season's value at the same calendar point will also be proportionally higher. This uses information the parent discards (cross-season magnitude comparison).",
      "rationale": "The parent uses only the absolute value at the analogue date, ignoring whether the season that produced that analogue was stronger or weaker than the most recently observed season. The long_lag case shows the 2023-24 season peaked at 411 (2024-04-06) while the analogue date 2023-11-18 has value 123; if the 2022-23 season peaked lower than 411, the true 2024-25 value at the target date is likely above 123.",
      "implementation_instructions": "1. Read inputs. Compute h as before. If h <= 4: persistence. 2. If h > 4: a) analogue_date = target_end_date - 364 days. b) Find single closest observation to analogue_date, call its value analogue_value. c) Define season boundaries: a flu season spans from the first Saturday on or after October 1 to the last Saturday on or before May 31 of the following year. d) Identify the season containing the last observation (most_recent_season) and the immediately preceding season (prior_season). e) peak_most_recent = max admissions in most_recent_season rows. f) peak_prior = max admissions in prior_season rows. g) If peak_prior > 0 and peak_most_recent > 0: ratio = peak_most_recent / peak_prior; forecast = analogue_value * ratio. h) Fallback: if peak_prior == 0 or prior_season has no rows, forecast = analogue_value. If most_recent_season has no rows, forecast = 0. 3. Clip to max(0, forecast). 4. Write output.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-06", "2023-11-18"],
        "expected": "forecast equals 123 * (peak_2023_24 / peak_2022_23) where peak_2023_24 is the max admissions in the Oct-2023 to May-2024 season (at least 411 per 2024-04-06); if peak_2022_23 < 411 then forecast > 123, otherwise forecast <= 123"
      }
    }
  ]
}