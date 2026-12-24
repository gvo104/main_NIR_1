{
  "directions": [
    {
      "title": "Short-lag seasonal ramp blend",
      "hypothesis": "Pure 364-day analogue (n001) was weaker overall, so it should not be the primary short-lag signal. But when the latest week jumps from a low prior week and the prior-year target week is much higher, seasonal ramp information is actionable; a 50/50 blend with the last value should reduce underforecast during early-season onset while leaving quiet or high-signal weeks unchanged.",
      "rationale": "In short_lag, 2024-11-02=15 is followed by 2024-11-09=55, and the closest prior-year target week 2023-11-25=178 is available, showing the seasonal ramp that parent persistence discards.",
      "implementation_instructions": "Implement as a standalone variant of the parent. Read task.json and history.csv; keep rows with date <= issue_date, sort by date. If no rows, predict 0. Compute lag_days = target_end_date - last_observed_date. For lag_days <= 60: let last and second_last be the last two values when available. Keep parent's low-value rule: if last < 30 and second_last < 30, predict their mean. Else if len(df) >= 2, 30 <= last < 100, second_last < 30, last >= 2 * second_last, and a 364-day target analogue A exists within 14 days then 28 days of target_end_date - 364 and A > 1.5 * last, predict 0.5 * (last + A). Otherwise predict last. For lag_days > 60, use the parent long-lag logic unchanged. Fallbacks: if A is missing or the trigger is not met, use the parent short-lag rule; if only one row exists, use last; replace non-finite values with 0 and clamp to >= 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2023-11-25"
        ],
        "expected": "lag<=60 branch; last=55, second=15, A=178 from 2023-11-25; trigger met (last<100, second<30, last>=2*second, A>1.5*last), output 0.5*(55+178)=116.5."
      }
    },
    {
      "title": "Long-lag current-season severity nudge",
      "hypothesis": "Long-lag parent relies on the unscaled 364-day target analogue. When the last observed level is far above the same prior-year date, the analogue may understate a stronger current seasonal regime; a 20% blend toward the last observed value under that condition should reduce bias with limited risk in normal years.",
      "rationale": "In long_lag, the last observed 2024-04-27=163 is much higher than the prior-year comparable 2023-04-29=37, while the prior-year target analogue is 2023-11-18=123; the parent would output 123 and discard the 163 versus 37 contrast.",
      "implementation_instructions": "Implement as a standalone variant of the parent. Read task.json and history.csv; keep rows with date <= issue_date, sort by date. If no rows, predict 0. Compute lag_days = target_end_date - last_observed_date. For lag_days > 60: find A as the closest value to target_end_date - 364 within 14 days, then within 28 days; if A is missing, use the parent fallbacks (median target-month previous-year value, median all values, 0). If A is found, let L be the last observed value and D the last observed date. Find B as the closest value to D - 364 within 14 days, then within 28 days. If B exists, B > 0, and L > 2 * B, predict 0.8 * A + 0.2 * L; otherwise predict A. For lag_days <= 60, use the parent short-lag logic unchanged. Fallbacks: if B is missing or B == 0, use A; if L is non-finite, use A; replace non-finite outputs with 0 and clamp to >= 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "lag>60 branch; A=123 from 2023-11-18, L=163 from 2024-04-27, B=37 from 2023-04-29; L>2B, output 0.8*123 + 0.2*163 = 131.0."
      }
    }
  ]
}