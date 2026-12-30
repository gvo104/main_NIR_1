{
  "directions": [
    {
      "title": "Bounded seasonal-ratio persistence for short lag",
      "hypothesis": "For lag_days <=28, the last observation is two weeks before target. The prior-year change from the week 364 days before the last observation to the week 364 days before target is a lead-time matched seasonal velocity signal. Scaling persistence by that clipped ratio when it is above 1 should reduce underprediction in rising flu weeks, while keeping persistence when the ratio is <=1 preserves the parent's robustness in flat or falling weeks.",
      "rationale": "The fixed short_lag case has last observed 2024-11-09=34, while the 364-day target analogue 2023-11-25=102 and 364-day last-row analogue 2023-11-11=54 give a 2-week prior-year rise of about 1.89 that pure persistence discards.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, and use only rows already in history. If history is empty or target_end_date is unavailable, write 0. Compute lag_days=(target_end_date-last_date).days. For lag_days<=28: base=last admissions. Set target_prior_anchor=target_end_date-364d and base_prior_anchor=last_date-364d. For each anchor choose the history date with minimum absolute difference within 14 days; if none, choose the overall nearest if within 21 days, otherwise None; on ties choose the earlier date. If target_prior is None or base_prior is None or base_prior<=0: if base==0 and target_prior is not None and target_prior>0, forecast=target_prior; otherwise forecast=base. Otherwise ratio=target_prior/base_prior. If base==0, forecast=target_prior if target_prior>0 else 0. If ratio<=1.0, forecast=base. If ratio>1.0, forecast=base*min(ratio,2.0). For lag_days>28 retain the parent annual-analogue branch unchanged. Replace non-finite values with 0, clamp to max(0, forecast), and write finite JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "Short-lag branch; base 34, target_prior 102, base_prior 54, ratio 1.888 is >1 and <=2, so prediction=34*102/54, about 64.22."
      }
    },
    {
      "title": "Long-lag annual analogue scaled by current/prior tail ratio",
      "hypothesis": "For lag_days>28, the parent uses only the prior-year target week. The current season's last released week, compared with the prior-year week 364 days earlier, indicates whether this year's season is stronger or weaker. Multiplying the prior-year analogue by a clipped current/prior tail ratio should move long-lag forecasts toward current-season intensity and reduce underprediction when the current season tail is higher, while clipping limits extrapolation risk.",
      "rationale": "The fixed long_lag case has prior-year target analogue 2023-11-18=72, but also last available 2024-04-27=86 versus prior-year 2023-04-29=19, showing a much stronger 2024 season tail than the prior-year analogue alone uses.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, and use only rows already in history. If history is empty or target_end_date is unavailable, write 0. Compute lag_days. For lag_days<=28 retain the parent persistence branch. For lag_days>28: compute base with the parent annual-analogue logic: anchor=target_end_date-364d, nearest within 7 days, else nearest within 14 days, else prior-year same-month median, else overall median; if base is None or non-finite, use the overall median, else 0. Compute current_tail=last admissions. Compute prior_tail as the observation nearest to last_date-364d within 14 days, else the overall nearest if within 21 days, else None; on ties choose the earlier date. If prior_tail is None, non-finite, or <=0, set factor=1.0. Else if current_tail is None, non-finite, or <0, set factor=1.0. Else if current_tail==0, set factor=0.75. Otherwise ratio=current_tail/prior_tail and factor=min(1.25, max(0.75, ratio)). forecast=base*factor. Replace non-finite values with 0, clamp to max(0, forecast), and write finite JSON.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "Long-lag branch; base=72, tail ratio=86/19=4.526 capped to 1.25, so prediction=72*1.25=90.0."
      }
    }
  ]
}