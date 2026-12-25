{
  "directions": [
    {
      "title": "Short-lag bounded momentum correction",
      "hypothesis": "For gap<=21, the parent uses only the last observation and one prior-year week. When the current week is below the prior-year analogue (ratio<0.5) and the latest week is rising, a small bounded momentum term should reduce underprediction during early-season acceleration; when the ratio is high and the week is falling, a symmetric bounded downward term should reduce overprediction. All other short-lag behavior and all longer-lag branches remain the parent behavior.",
      "rationale": "The short_lag fixed input shows a visible catch-up signal: 2024-11-02 is 15 and 2024-11-09 is 55, while the prior-year target analogue is 2023-11-25 at 178, giving 55/178<0.5 with a positive 40-admission week-over-week change that the parent discards.",
      "implementation_instructions": "Modify only the gap_days <= 21 branch of the parent program. Read ./input/task.json and ./input/history.csv, sort by date, and if history is empty write 0. Compute last_date, last_obs, and gap_days as in the parent. Find seasonal_analogue as the admissions row closest to target_end_date - 364 days within 21 days; break ties by earlier date. If seasonal_analogue is missing or 0, forecast = last_obs and skip adjustment. Otherwise compute ratio = last_obs / seasonal_analogue. Use the parent weights: 0.4 if ratio < 0.5, 0.6 if ratio > 2.0, else 0.5. Compute base_forecast = weight * last_obs + (1-weight) * seasonal_analogue. Let previous_obs be the admissions value in the previous row; if there is no previous row, set previous_obs = last_obs. Compute momentum = last_obs - previous_obs. If ratio < 0.5 and momentum > 0, add adj = 0.25 * min(momentum, last_obs). Else if ratio > 2.0 and momentum < 0, add adj = 0.25 * min(-momentum, last_obs), which is negative. Else adj = 0. forecast = max(0, base_forecast + adj). If any computed quantity is non-finite, fall back to base_forecast if finite, else last_obs if finite, else 0. Leave the 21<gap<=60, 60<gap<=120, and gap>120 branches unchanged. The method is deterministic and uses only released rows.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2023-11-25"
        ],
        "expected": "gap=14 enters the short branch; analogue=178, last=55, ratio<0.5, momentum=55-15=40, so prediction=0.4*55+0.6*178+0.25*40=138.8."
      }
    },
    {
      "title": "Long-lag base-weight decay at extreme gaps",
      "hypothesis": "For gap>120 the parent uses a fixed 0.85 prior-year target weight and 0.15 prior-year base weight. As the availability gap grows, the base week is farther from the prior-year target week and less seasonally informative; reducing the base weight to 0.05 for gap>=185 should let the prior-year target anchor dominate while preserving a small fallback component, improving forecasts on the largest-lag origins.",
      "rationale": "The long_lag fixed input has a 203-day gap from 2024-04-27 to 2024-11-16, with prior-year target 2023-11-18=123 and prior-year base 2023-04-29=37; the parent's fixed 15% base weight depresses the November seasonal anchor, and the gap-specific relevance of that base week is discarded.",
      "implementation_instructions": "Modify only the gap_days > 120 branch of the parent program. Read ./input/task.json and ./input/history.csv, sort by date, and if history is empty write 0. Compute last_date, last_obs, and gap_days as in the parent. Compute target_value as the admissions value closest to target_end_date - 364 days within 21 days, and base_value as the admissions value closest to last_date - 364 days within 21 days, using the parent tie-breaking. Set base_weight = 0.05 if gap_days >= 185, otherwise base_weight = 0.15. If target_value is not None: if base_value is not None, forecast = (1-base_weight)*target_value + base_weight*base_value; otherwise forecast = (1-base_weight)*target_value + base_weight*last_obs. If target_value is None, retain the parent fallback: use the closest overall row to target_end_date - 364 days if present; if that is unavailable, use the mean of the last min(3, len(history)) admissions values. If the result is non-finite, use target_value if finite, else last_obs if finite, else 0. Clip to nonnegative. Leave all other branches unchanged. The method is deterministic and uses only released rows.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap=203 from 2024-04-27 to target_end_date is >=185, target_value=123, base_value=37, so prediction=0.95*123+0.05*37=118.6."
      }
    }
  ]
}