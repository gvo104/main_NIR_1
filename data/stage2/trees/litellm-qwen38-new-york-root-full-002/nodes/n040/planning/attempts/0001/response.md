{
  "directions": [
    {
      "title": "Short-lag prior-year interval multiplier",
      "hypothesis": "For h<=4, persistence discards the prior-year change over the same short interval. Multiplying the last value by a clipped previous-year ratio (target analogue / last analogue) should reduce MAE when the current season is following a prior-year rise or fall, especially at 14-day leads where onset trend is strongest.",
      "rationale": "The diagnostic flags repeated predictions vs n008; short_lag shows 2024-11-09=55 while 2023-11-11=88 and 2023-11-25=178, a prior-year 14-day doubling that parent persistence ignores.",
      "implementation_instructions": "Load task.json and history.csv; sort by date. If history is empty write 0. Let last_date, last_val be the final row. h=max(1, round((target_end_date-last_date).days/7)). If h<=4: a=last_date-364 days, b=target_end_date-364 days. For a and b choose the row with minimum absolute day difference; treat as missing if >21 days. Let x be value at a and y value at b. If both exist and x>0: m=y/x; m=clip(m,0.5,2.0); forecast=last_val*m. Otherwise forecast=last_val. If h>4: keep parent single-point annual analogue: analogue=target_end_date-364 days; forecast=closest row value, fallback last_val. Missing prior-year rows, zero x, or nonfinite m use m=1. Tie on distance choose earliest date. Clip forecast to max(0, forecast) and write JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "h=2 short branch; multiplier 178/88=2.023 clipped to 2.0, so forecast=55*2.0=110.0, not parent/n008 55."
      }
    },
    {
      "title": "Long-lag YoY-scaled annual analogue",
      "hypothesis": "For h>4, the single previous-year analogue captures phase but discards year-over-year severity shifts. Scaling the analogue by a clipped ratio of the latest same calendar date to the previous same calendar date should lower MAE when the two most recent seasons show a level shift, with a tight clip limiting stale-spring noise.",
      "rationale": "long_lag base analogue 2023-11-18=123, but supplied rows show 2024-04-27=163 versus 2023-04-29=37; the parent ignores this YoY increase and repeats n008's 123.",
      "implementation_instructions": "Load task.json and history.csv; sort by date. If empty write 0. last_date, last_val from final row. h=max(1, round((target_end_date-last_date).days/7)). If h<=4: forecast=last_val. If h>4: base=target_end_date-364 days; base_val=closest row value, fallback last_val if none. ref_date=last_date, ref_val=last_val; prior_ref=ref_date-364 days; find closest row to prior_ref. If found within 21 days and p>0: s=ref_val/p; s=clip(s,0.5,1.5); forecast=base_val*s. Otherwise forecast=base_val. Missing p, zero p, or nonfinite s use s=1. Tie choose earliest date. Clip forecast to max(0, forecast) and write JSON.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "h=29 long branch; base=123, scale=163/37=4.405 clipped to 1.5, so forecast=123*1.5=184.5, not parent/n008 123."
      }
    }
  ]
}