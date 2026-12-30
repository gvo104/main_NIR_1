{
  "directions": [
    {
      "title": "Recent-anchored 52-week seasonal multiplier",
      "hypothesis": "The 52-week counterpart of the last released observation is the appropriate previous-year anchor when the last observation is not two weeks before the target. Scaling the recent value by the multiplier from that counterpart to the target's 52-week analogue should make stale-data forecasts vary with the seasonal transition instead of collapsing to the recent level or repeating the same current-level forecast, while 14-day-lag origins remain essentially the parent ratio.",
      "rationale": "long_lag supplies 2024-04-27=150, its 52-week counterpart 2023-04-29=110, and the target's 52-week analogue 2023-11-18=373, giving a non-unit seasonal multiplier of about 3.39 that the fixed target-378 anchor does not use.",
      "implementation_instructions": "Use ./input/task.json and ./input/history.csv; sort by date and keep rows with date <= issue_date. If no rows, output 0. Let recent_date and recent be the last row. Find A at target_end_date - 364 days and R at recent_date - 364 days, preferring an exact date, then nearest within 7 days, then within 14 days; break ties by earliest date. If A is missing, prediction = recent. If A is available and R is missing or <= 0, try R2 at target_end_date - 378 days with the same matching. If A and R or R2 are finite positive, prediction = recent * A / R; otherwise prediction = A. Clamp to a finite nonnegative number.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "long_lag uses the multiplier branch with 2024-04-27=150, 2023-04-29=110, and 2023-11-18=373, giving 150*373/110 ~ 508.6."
      }
    },
    {
      "title": "Additive last-year seasonal residual",
      "hypothesis": "The previous year's absolute change between the recent date's 52-week counterpart and the target's 52-week analogue can be added to the current recent value. This uses the direct target-season level and the current-season departure, which should help when a multiplicative ratio is unstable or over-scales low current levels, and it produces forecasts that change with the target season rather than repeating a current-level estimate.",
      "rationale": "short_lag supplies target analogue 2023-11-25=534, recent's counterpart 2023-11-11=427, and recent 2024-11-09=182, so the previous-year absolute seasonal change is +107 while the current season is 245 below its counterpart.",
      "implementation_instructions": "Use ./input/task.json and ./input/history.csv; sort by date and keep rows with date <= issue_date. If no rows, output 0. Let recent_date and recent be the last row. Find A at target_end_date - 364 days and R at recent_date - 364 days, preferring an exact date, then nearest within 7 days, then within 14 days; break ties by earliest date. If A and R are available, prediction = A + (recent - R). If A is available but R is missing, prediction = A. If R is available but A is missing, prediction = recent. If neither is available, prediction = mean of the last 3 observations. No division is required; if an optional ratio fallback is added later, require denominator > 0. Clamp to a finite nonnegative number.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short_lag uses the additive branch with 2024-11-09=182, 2023-11-11=427, and 2023-11-25=534, giving 534 + (182 - 427) = 289."
      }
    }
  ]
}