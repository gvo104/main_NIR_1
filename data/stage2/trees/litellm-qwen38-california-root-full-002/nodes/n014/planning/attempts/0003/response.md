{
  "directions": [
    {
      "title": "Horizon-aware 4-week trend plus seasonal ratio",
      "hypothesis": "For the 28 short-lag origins (14-day target gap), the parent's seasonal ratio is useful but its trend term uses a fixed one-week beta and ignores the calendar horizon and multi-week momentum. Fitting a 4-week local slope and scaling it by the number of weeks to target should reduce MAE when recent admissions trend, while retaining the prior-year ratio; if the slope or seasonal anchors are unavailable, it falls back to the parent behavior.",
      "rationale": "Parent n014 reduced MAE from 465.7 to 454.5 by adding seasonal ratio, and 28 of 35 origins are 14-day short-lag; short_lag recent rows show 2024-10-19=70, 2024-10-26=130, 2024-11-02=89, 2024-11-09=142, a multi-week rise that the parent's one-week 0.3*(142-89) term underweights for a 14-day target.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date and use only supplied rows. Let target=target_end_date, last_date/last be the final row, gap_days=(target-last_date).days. If gap_days<=28: h_weeks=max(0.0,(target-last_date).days/7.0). Take the last up to 4 rows; if at least 2 rows exist, compute the deterministic least-squares slope of admissions versus (date-last_date).days/7; otherwise slope=0. local_fc=last+slope*h_weeks; if local_fc is nonfinite set it to last and clip to >=0. Compute ly_target=target-364d and ly_current=last_date-364d; find the closest history rows within 21 days. If both exist and ly_current>0, ratio=ly_target/ly_current, seasonal_fc=last*ratio, forecast=0.6*seasonal_fc+0.4*local_fc; otherwise forecast=local_fc. If gap_days>28, retain the parent long-lag rule: closest row to target-364 within 14 days, else median of last 4, else last. Clip nonnegative and replace nonfinite values with last before writing prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Short-lag seasonal branch active: 2023-11-11=231 and 2023-11-25=459 are within 21 days of the 364-day anchors; 4-row local trend ending 2024-11-09=142 gives slope 17.5 and local 177, so prediction is finite nonnegative about 240."
      }
    },
    {
      "title": "Bounded current-amplitude adjusted annual analogue for long lag",
      "hypothesis": "For the seven long-lag origins (161-203 day gaps), the parent uses only last year's target week and discards current level. When the recent level is above the same prior-year period, the target-week amplitude is likely amplified; a bounded multiplicative adjustment of the annual analogue, blended with the recent median, should reduce systematic under-forecast on elevated seasons and remains close to the parent when current/prior level ratio is near 1.",
      "rationale": "The seven long-lag origins are 161-203 days from the last observation; long_lag shows last 2024-04-27=151 and last-4 median 152.5, while 2023-04-29=26 and 2023-11-18=360, so the parent's 360 annual analogue discards a large current/prior level difference.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date and use only supplied rows. Let target=target_end_date, last_date/last be the final row, gap_days=(target-last_date).days. If gap_days>28: analogue_date=target-364d; analogue=closest row within 14 days, otherwise median of last 4, otherwise last. current_anchor=median of last 4 rows, otherwise last, otherwise 0. prior_current_date=last_date-364d; prior_current=closest row within 28 days. If analogue is finite and prior_current exists and prior_current>0: scale=min(1.5,max(0.7,current_anchor/prior_current)); adjusted=analogue*scale; forecast=0.75*adjusted+0.25*current_anchor. If prior_current is missing or zero: forecast=analogue. If analogue is missing: forecast=current_anchor. If gap_days<=28, retain the parent short-lag seasonal-ratio/trend logic. Clip nonnegative and replace nonfinite values with last before writing prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "Long-lag adjusted branch active: analogue 360 from 2023-11-18, prior_current 26 from 2023-04-29, last-4 median ending 2024-04-27 is 152.5; scale clamps to 1.5, prediction about 0.75*540+0.25*152.5=443.1, finite nonnegative."
      }
    }
  ]
}