{
  "directions": [
    {
      "title": "Damped seasonal-ratio persistence for short-lag origins",
      "hypothesis": "At 14-day forecast origins, pure persistence captures the current level but discards seasonal acceleration visible in prior-year matching dates. Scaling the last observation by a damped 52-week ratio (prior target week / prior last week) should reduce MAE on the 28 short-lag origins when both prior-year anchors exist and the ratio is not extreme; fall back to persistence otherwise.",
      "rationale": "The fixed short_lag input shows a sharp recent increase from 2024-11-02 (101) to 2024-11-09 (347), while the matching prior-year rows move from 2023-11-11 (462) to 2023-11-25 (701), a seasonal ramp that last-value persistence underweights.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json. Parse target_end_date. Sort history by date and keep rows with finite admissions >= 0; if empty, prediction is 0.0. Let last_date and last_value be the final row. Compute lag_days = (target_end_date - last_date).days using calendar dates, not row offsets. If lag_days <= 28: find A_t, the admissions value at the history date closest to target_end_date - 52*7 days, accepting only dates within 7 days; find A_l, the admissions value at the history date closest to last_date - 52*7 days, accepting only dates within 7 days. If A_l is missing, nonfinite, or <= 0, prediction = last_value. If A_t is missing or nonfinite, prediction = last_value. Otherwise ratio = A_t / A_l; if 0.5 <= ratio <= 2.0, prediction = last_value * (1 + 0.5 * (ratio - 1)); otherwise prediction = last_value. If lag_days > 28, prediction = last_value for this direction. Clip prediction to >= 0, replace nonfinite with 0, and write a JSON object containing only the prediction number to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "lag=14 selects the short branch; A_l=2023-11-11 (462) and A_t=2023-11-25 (701) are within 7 days of the 52-week anchors, last=2024-11-09 (347), ratio=1.517 in bounds, prediction=347*(1+0.5*(701/462-1)) ~436.8."
      }
    },
    {
      "title": "Damped prior-year anchor for long-lag origins",
      "hypothesis": "For the 7 origins with 161-203-day lags, the parent's raw prior-year same-week anchor is on average worse than persistence, but it may still carry seasonal direction. Replacing the raw anchor with a damped blend, 0.75*last_value + 0.25*anchor, should reduce large seasonal-anchor errors while retaining a seasonal pull; use persistence if no acceptable anchor exists.",
      "rationale": "The selected parent has MAE 416.54, worse than the persistence ancestors at 407.74. The released lag counts show 28 short-lag origins and 7 long-lag origins; because the parent uses the same last-value branch for short lags, the regression is consistent with the unshrunken long-lag seasonal branch adding error on the long horizons.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json. Parse target_end_date. Sort history by date and keep rows with finite admissions >= 0; if empty, prediction is 0.0. Let last_date and last_value be the final row. Compute lag_days = (target_end_date - last_date).days using calendar dates, not row offsets. If lag_days <= 28, prediction = last_value. If lag_days > 28: find anchor, the admissions value at the history date closest to target_end_date - 52*7 days, accepting only dates within 14 days. If no anchor is found or anchor is nonfinite, prediction = last_value. Otherwise prediction = 0.75 * last_value + 0.25 * anchor. Clip prediction to >= 0, replace nonfinite with 0, and write a JSON object containing only the prediction number to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "lag=203 selects the long branch; the 52-week anchor is 2023-11-18 (652) within tolerance and last=2024-04-27 (266), so prediction=0.75*266+0.25*652=362.5, finite nonnegative."
      }
    }
  ]
}