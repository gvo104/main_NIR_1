{
  "directions": [
    {
      "title": "Short-lag seasonal-anchor forecast",
      "hypothesis": "For targets within 28 days of the last released week, the parent's OLS trend uses only the last 8 weeks and can over-extrapolate a steep flu upturn. Anchoring the forecast to the same calendar week last year, scaled by the latest observation relative to that same prior-year week, should reduce MAE on short-lag origins by using calendar information the parent discards. Expected benefit is largest when the recent slope is steep or noisy and the prior-year target/comparable weeks exist in history.",
      "rationale": "In the supplied short_lag case, target_end 2024-11-23 has prior-year target 2023-11-25 with 4387 admissions and prior-year last-observation week 2023-11-11 with 2776; the latest released observation 2024-11-09 is 2516. The parent short-lag branch does not use these calendar values. A seasonal anchor yields 4387*2516/2776, about 3976.11, a finite phase-consistent estimate, while the ancestor path shows a simpler persistence MAE of 6332.71 was lower than the linear branch's 7089.66, supporting a less trend-extrapolating short-lag mechanism.",
      "implementation_instructions": "Implement a standalone variant that replaces only the gap<=28 branch; keep the parent long-lag branch unchanged. Read ./input/task.json and ./input/history.csv, sort by date. If no rows, write 0.0; if fewer than 3 rows, write the last admission. Let last_date and last_value be the final row, and gap=(target_end_date-last_date).days. If gap<=28: set target_analogue_date=target_end_date-364d and comparable_date=last_date-364d. Choose A as the admission at the history date closest to target_analogue_date, and B as the admission at the date closest to comparable_date. If the closest A or B date is more than 84 days from its anchor, fallback to last_value. Otherwise, if B is positive and finite, compute ratio=last_value/B, clip ratio to [0.5, 2.0], and set prediction=A*ratio if A is positive and finite, else last_value. If B is zero or not positive, prediction=A if A is positive and finite, else last_value. If gap>28, execute the parent's current long-lag seasonal ratio logic exactly. Clamp to finite nonnegative and write the prediction object to ./working/prediction.json. This uses only released history and target dates; no future data are used.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "gap=14 days so the short-lag seasonal-anchor branch is used; A=4387 from 2023-11-25, B=2776 from 2023-11-11, ratio=2516/2776=0.906 inside the clip, prediction=4387*2516/2776 about 3976.11."
      }
    },
    {
      "title": "Bounded long-lag seasonal ratio",
      "hypothesis": "For long-lag origins, the parent multiplies the prior-year target analogue by last_obs/B with no bound. When B is small, one noisy prior-year week can create an extreme multiplier. Bounding the ratio should reduce MAE on the seven long-lag origins by keeping winter forecasts in a plausible seasonal range while still allowing the current season to be stronger or weaker than last year. Expected benefit is strongest when B is small and the raw ratio exceeds the clip.",
      "rationale": "The released long_lag case exposes the mechanism: A=2023-11-18=3422, B=2023-04-29=909, last_obs=2024-04-27=2337, raw ratio=2337/909 about 2.57 and the unbounded prediction would be 8797. The path MAE rose from 7089.66 at n002 to 7696.01 at n007; without attributing the cause, the code/data pair shows a concrete unbounded multiplier that a bounded variant can remove.",
      "implementation_instructions": "Implement a standalone variant that replaces only the gap>28 branch; keep the parent short-lag linear branch unchanged. Read ./input/task.json and ./input/history.csv, sort by date. If no rows, write 0.0; if fewer than 3 rows, write the last admission. Let last_date and last_value be the final row, and gap=(target_end_date-last_date).days. If gap>28: set target_analogue_date=target_end_date-364d and comparable_date=last_date-364d. Select A as the admission closest to target_analogue_date and B as the admission closest to comparable_date. If A is missing or not finite, fallback to last_value. If B is positive and finite, raw_ratio=last_value/B, adjusted_ratio=clip(raw_ratio, 0.5, 2.0), prediction=A*adjusted_ratio. If B is zero or not finite, prediction=A. If gap<=28, execute the parent's current OLS linear trend branch exactly. Clamp to finite nonnegative and write the prediction object to ./working/prediction.json. All calculations are O(n) and deterministic.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap=203 days so the long-lag bounded-ratio branch is used; A=3422 from 2023-11-18, B=909 from 2023-04-29, raw ratio=2337/909 about 2.57 is clipped to 2.0, prediction=3422*2.0=6844."
      }
    }
  ]
}