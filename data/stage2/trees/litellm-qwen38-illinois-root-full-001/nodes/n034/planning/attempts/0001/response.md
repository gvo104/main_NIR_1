{
  "directions": [
    {
      "title": "Short-lag momentum blend",
      "hypothesis": "For the 28 origins with a 14-day target gap, admissions during winter onset can follow short-term momentum. When the last three weekly admissions rise, blending the parent Holt-Winters estimate with a six-week linear trend should reduce MAE on accelerating short-lag weeks.",
      "rationale": "The short_lag fixed input has last six values 2, 1, 5, 12, 27, 34 and target 2024-11-23 is two weeks after 2024-11-09. The parent, which repeats n007, uses only the smoothed seasonal/trend fit and discards the explicit recent slope available at forecast time.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date; sort and deduplicate dates; reindex to a complete W-SAT grid from first to last date, interpolate linearly and ffill. Compute steps = max(0, (target_end_date - last_date).days // 7); if steps <= 0, write the last value. Compute base exactly as parent: if grid length >= 105 fit additive seasonal ExponentialSmoothing with period 52 and forecast steps, otherwise fit damped additive trend; on exception set base to last value. If gap_days = (target_end_date - last_date).days is <= 14 and grid length >= 4, fit a line to the last min(6, len) grid values using x = 0..k-1, set trend = a + b*(k + steps - 1), and if k >= 3, y[-1] > y[-2] > y[-3], and trend > last value, write 0.6*base + 0.4*trend; otherwise write base. If base is not finite, use trend when available, else last value. Clamp to a finite nonnegative number and write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Because gap_days=14 and the last three supplied values 12, 27, 34 are strictly increasing, the code enters the increasing-ramp branch and writes 0.6*Holt-Winters + 0.4*six-week linear trend rather than the pure parent estimate."
      }
    },
    {
      "title": "Long-gap calendar seasonal anchor",
      "hypothesis": "For origins where the latest released observation is more than 12 weeks before target_end_date, the seven long-lag origins at 161-203 days, the 52-week flu cycle is more informative than extrapolating a damped trend many weeks forward. Anchoring on the same week in prior years should lower long-horizon MAE.",
      "rationale": "The long_lag fixed input has last observation 2024-04-27=86, target 2024-11-16, and calendar prior 2023-11-18=72. The parent's n_obs<105 fallback uses a damped trend and discards this calendar prior; the parent result also repeats n007, so a distinct seasonal mechanism is needed.",
      "implementation_instructions": "Read, sort, deduplicate, and reindex history as in the parent. Compute base as parent: seasonal HW when grid length >= 105, otherwise damped trend; fallback last value. Let gap_days = (target_end_date - last_date).days. If gap_days >= 140: for offsets 364, 728, and 1092 days, candidate = target_end_date - offset; in the dated history find exact candidate, else nearest date within 7 days, ties earlier; collect found admissions. Do not use unbounded ratio scaling. If at least one prior value exists, anchor = median(values); otherwise anchor = None. Compute adjustment only if anchor is finite: if last_date - 364 has a found prior, adj = 0.10 * (last_value - prior_last), clipped to [-0.25*anchor, 0.25*anchor] when anchor > 0, else adj = 0; otherwise adj = 0. If anchor is finite, forecast = anchor + adj; else forecast = base. If forecast is not finite, use base, then last value. Clamp to finite nonnegative and write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "Because gap_days=203 triggers the long-gap branch, target 2024-11-16 maps to prior week 2023-11-18=72 and last 2024-04-27=86 maps to 2023-04-29=19; the code uses the seasonal anchor plus capped adjustment instead of the parent damped-trend fallback."
      }
    }
  ]
}