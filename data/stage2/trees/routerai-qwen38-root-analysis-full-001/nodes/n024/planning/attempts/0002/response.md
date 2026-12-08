{
  "directions": [
    {
      "title": "Additive seasonal-bridge for short-lag",
      "hypothesis": "During peak flu season (admissions > 1000), the absolute week-over-week change is more stable than the ratio. Replacing the multiplicative scaling last_obs*(A/B) with the additive form last_obs+(A-B) should reduce MAE on the 28 short-lag origins where values are large, because the absolute delta between calendar positions year-over-year is less sensitive to the base level than the ratio.",
      "rationale": "In the short_lag fixed input, the last observation is 2516 (2024-11-09) and the seasonal analogues are A=4387 (2023-11-25) and B=2776 (2023-11-11). The multiplicative approach gives 2516*(4387/2776)=3975, while the additive gives 2516+(4387-2776)=4127. The additive form is less sensitive to the base level: when the base is large, a fixed absolute change is more realistic than a fixed proportional change, since flu admissions have a natural ceiling and the absolute weekly increment during the steep ascent is more consistent than the ratio.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days = (target_end_date - last_observed_date).days. If target_lag_days <= 14 (short-lag): find A = admissions at nearest row to (target_end_date - 364d) within 7d tolerance; find B = admissions at nearest row to (last_observed_date - 364d) within 7d tolerance. If both A and B exist: if base (last obs) > 1000, prediction = base + (A - B); else prediction = base * clip(A/B, 0.5, 2.0). If only A exists: prediction = A if A > 0 else base. If neither: prediction = base. Clip prediction to [0, inf]. If target_lag_days > 14 (long-lag): unchanged from parent (seasonal-ratio adjusted annual analogue with median of last 4 YoY ratios, clipped to [0.5, 2.0]). Fallbacks: n_rows=0 gives 0.0; n_rows=1 gives that value; if A-B is negative and base+(A-B) < 0, use 0.0. Required inputs: history.csv (date, admissions), task.json (target_end_date). No external data needed.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "Branch taken: base=2516 > 1000, so additive path. A=4387 (2023-11-25), B=2776 (2023-11-11), prediction = 2516 + (4387-2776) = 4127."
      }
    },
    {
      "title": "Phase-aware ratio clip for long-lag",
      "hypothesis": "For long-lag origins (161-203 days ahead), the current season's phase (e.g., descending spring tail) differs from the target's phase (e.g., winter peak). The median YoY ratio from the current phase overstates the target season's intensity. Tightening the ratio clip from [0.5, 2.0] to [0.8, 1.3] when the last observation's value is below 50% of the target's annual analogue should reduce overprediction on the 7 long-lag origins.",
      "rationale": "In the long_lag fixed input, the last observation is 2337 (2024-04-27, descending spring tail) and the target's annual analogue is 3422 (2023-11-18, winter peak). The last 4 observations (5911, 5445, 4951, 3957) have very high YoY ratios because the 2024 spring season was anomalously intense relative to 2023 spring. The median ratio would be well above 2.0, clipped to 2.0, giving prediction = 3422*2.0 = 6844. However, an anomalously intense spring does not imply an equally intense winter; the ratio between seasons is not the same as the ratio within a season. A tighter clip of [0.8, 1.3] would give 3422*1.3 = 4449, which is more conservative and likely closer to the true winter peak.",
      "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days. If target_lag_days <= 14: unchanged from parent (seasonal-bridge ratio with multiplicative scaling, clip [0.5, 2.0]). If target_lag_days > 14 (long-lag): if n_rows >= 55: find A = admissions at nearest row to (target_end_date - 364d). Compute median R of YoY ratios for last 4 observations (each obs / its nearest 364d analogue, only where analogue > 0). Determine phase mismatch: if last_obs_value < 0.5 * A, use tight clip [0.8, 1.3]; otherwise use standard clip [0.5, 2.0]. Apply: prediction = A * clip(R, clip_low, clip_high). If len(ratios) < 2: prediction = A. If n_rows < 55: prediction = median of all admissions. Fallbacks: n_rows=0 gives 0.0; n_rows=1 gives that value; if no valid ratios, use A directly. Required inputs: history.csv, task.json. No external data.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"],
        "expected": "Branch: last_obs=2337 < 0.5*3422=1711 is FALSE (2337 > 1711), so standard clip [0.5, 2.0] applies. A=3422 (2023-11-18). Median R from last 4 ratios is high (>2), clipped to 2.0, prediction = 3422*2.0 = 6844."
      }
    }
  ]
}