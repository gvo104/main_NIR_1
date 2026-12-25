{
  "directions": [
    {
      "title": "Short-lag persistence with seasonal-kernel prior",
      "hypothesis": "For 14-day-lag origins the last value is strongest; annual analogue alone (532.71) is worse than the parent, so it should be only a small prior. A blend forecast=0.8*last+0.2*S, where S is a distance-weighted mean of previous-year rows within 21 days of target-364, should reduce repeated pure-persistence forecasts and lower MAE when the recent week is an isolated zero/spike or when seasonal onset matters.",
      "rationale": "short_lag releases 2024-11-09=55 after 0-15 recent weeks, while 2023-11-25=178 and 2023-11-11=88 are released; the parent's short branch discards this target-specific seasonal evidence.",
      "implementation_instructions": "Use the parent input/output contract. Read task.json and history.csv, sort by date. If history is empty, write 0. Compute last_date and lag_days=(target_end_date-last_date).days. If lag_days<=60: L=last admissions. Let P=target_end_date-364d. Seasonal set=rows with |date-P|<=21d. If nonempty, S=weighted mean of admissions with w=exp(-|date-P|/14d); if weight sum is zero or not finite, use unweighted mean. If no seasonal set, fallback to median of same month previous year, then median of all rows, then L. Forecast=0.8*L+0.2*S. If lag_days>60, keep the parent long-lag annual-analogue hierarchy unchanged. Finally clip to max(0.0, finite value) and write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "lag=14 selects short branch; forecast=0.8*55+0.2*S, with S the weighted seasonal mean of released rows near 2023-11-23 including 2023-11-25=178 and 2023-11-11=88; output is finite nonnegative."
      }
    },
    {
      "title": "Long-lag seasonal-kernel interpolation",
      "hypothesis": "For 161-203-day lags the parent's hard nearest previous-year week can repeat the same value for nearby targets and ignores the smooth seasonal curve. A distance-weighted kernel over previous-year rows within 49 days of target-364 makes long-lag forecasts depend on the exact target date, expected to reduce repeated forecasts and lower MAE on the 7 long-lag origins.",
      "rationale": "long_lag has target 2024-11-16, P=2023-11-16, released 2023-11-18=123, and latest 2024-04-27=163; the single-nearest parent logic discards neighboring previous-year weeks that differentiate target dates.",
      "implementation_instructions": "Use the parent input/output contract. Read task.json and history.csv, sort by date. If history is empty, write 0. Compute last_date and lag_days=(target_end_date-last_date).days. If lag_days<=60, keep parent persistence. Else compute P=target_end_date-364d. Seasonal set=rows with |date-P|<=49d. If nonempty, forecast=weighted mean of admissions with w=exp(-|date-P|/14d); if weight sum is zero or not finite, use unweighted mean. If no seasonal set, fallback to parent long-lag hierarchy: closest within 14d of P, closest within 28d, median same month previous year, median same month any year, median all. Clip to max(0.0, finite value) and write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "lag=203 selects long branch; P=2023-11-16, 2023-11-18=123 is 2 days from P and receives the largest seasonal weight, while 2024-04-27=163 is outside the 49-day seasonal window and is not used; output finite nonnegative."
      }
    }
  ]
}