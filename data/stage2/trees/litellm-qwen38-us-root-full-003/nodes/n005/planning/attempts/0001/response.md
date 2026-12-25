{
  "directions": [
    {
      "title": "Lag-aware persistence with long-gap seasonal blend",
      "hypothesis": "The latest released value is the strongest signal when the target is within about 28 days, while a 364-day prior same-week value is more reliable when the latest value is months old. Using persistence on fresh origins and a seasonal blend on long-gap origins should reduce the parent's overreliance on seasonal averages on the 28 fresh origins while still using seasonality on the 7 stale origins.",
      "rationale": "The parent uses only prior-year same-week observations except when none are found, ignoring the last released value; baseline persistence n000 has MAE 6332.71 versus parent 11569.77, and the released validation lags show 28 origins at 14 days from last observation to target.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date, and keep only date <= issue_date and date < target_end_date. If no rows remain, write 0. Let last_date be the maximum date and last_val its admissions (0 if empty). Set seasonal_anchor = target_end_date - Timedelta(days=364) and seasonal_val = admissions of the closest remaining date within 28 days of seasonal_anchor, ties by earlier date; if none, seasonal_val = last_val and seasonal_weight = 0. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28, forecast = last_val. Else if gap_days <= 91, persistence_weight = 0.5 and seasonal_weight = 0.5. Else persistence_weight = 0.3 and seasonal_weight = 0.7, except if seasonal_val was unavailable then forecast = last_val. For blended cases forecast = persistence_weight*last_val + seasonal_weight*seasonal_val. Replace nonfinite values with last_val, clip to 0, and write {\"prediction\": forecast} to ./working/prediction.json. Fallbacks: empty history -> 0; missing issue_date -> use target_end_date as the release cutoff; no seasonal match -> pure persistence; zero/missing last_val -> use seasonal when available.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap_days=203, so stale blend with persistence_weight=0.3; last 2024-04-27=2337 and nearest 364-day-prior 2023-11-18=3422, forecast=0.3*2337+0.7*3422=3096.5."
      }
    },
    {
      "title": "Damped recent trend with seasonal fallback",
      "hypothesis": "At 14-day leads, the change over the last 2-3 weekly observations often contains short-term momentum during a flu-season rise or decline. A damped slope from the last three points should improve forecasts when that slope is stable, while persistence/seasonal fallbacks protect against noisy or stale inputs.",
      "rationale": "short_lag recent_rows show 2024-10-26=1070, 2024-11-02=1440, and 2024-11-09=2516, a clear positive recent slope, while the parent would rely on prior-year same-calendar-week values such as 2023-11-25=4387 and discard this fresh movement.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date, and keep only date <= issue_date and date < target_end_date. If empty, write 0. Let last_date and last_val be the final observation. If (target_end_date - last_date).days <= 28, select the last three observations; if at least three exist and their first-to-last date span is >0, compute weeks_span=(last_date-first_date).days/7 and slope=(last_val-first_val)/weeks_span. Let horizon_weeks=(target_end_date-last_date).days/7 and forecast=last_val + 0.5*slope*horizon_weeks. If fewer than three observations are available, weeks_span is zero, slope/horizon is nonfinite, or forecast < 0, use the fallback. Fallback: seasonal_anchor=target_end_date-Timedelta(days=364); use the closest history value within 28 days of seasonal_anchor if present, otherwise last_val. If (target_end_date - last_date).days > 28, use the fallback directly. Replace nonfinite forecast with the fallback, clip to 0, and write ./working/prediction.json. Fallbacks: no history -> 0; missing issue_date -> cutoff target_end_date; no seasonal match -> last_val.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "fresh trend branch uses values 1070,1440,2516; span=2 weeks, slope=723, horizon=2 weeks, forecast=2516+0.5*723*2=3239.0."
      }
    }
  ]
}