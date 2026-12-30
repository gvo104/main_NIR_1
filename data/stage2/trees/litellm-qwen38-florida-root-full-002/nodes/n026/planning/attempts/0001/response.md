{
  "directions": [
    {
      "title": "Most-recent YoY ratio seasonal analogue",
      "hypothesis": "At 14-day origins the latest week is the closest signal to the target. Replacing the parent's median of three YoY ratios with the single most-recent YoY ratio should lower MAE when the last week marks a level shift, especially on the 28 short-lag origins.",
      "rationale": "Ancestor n005 using the single most-recent ratio had MAE 369.16, better than parent n026 median at 456.04; short_lag's last week 2024-11-09 is 347 after 101 and 113, a fresh momentum point that a 3-week median would attenuate.",
      "implementation_instructions": "Read task.json and history.csv; parse dates, sort ascending. Use calendar days, not row offsets. If no rows, write 0.0. Let T=target_end_date. find(x)=exact admissions at x, else nearest within 14 days (ties earlier), else None. A=find(T-364 days); if None, A=median(admissions), if no history 0.0. Let (v,d)=last row. lag=(T-d).days; e=find(d-364 days). If lag<=42 and e is not None and e>0: scale=clamp(v/e,0.2,5.0); pred=A*scale. Otherwise pred=A. If pred is non-finite set 0.0, then max(0,pred), and write JSON with key prediction and value pred.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "T=2024-11-23; lookup 2023-11-25 gives A=701; last 2024-11-09=347 maps to 2023-11-11=462; lag=14 so raw-ratio branch outputs 701*347/462 ~526.5."
      }
    },
    {
      "title": "Long-lag shrunk cross-season intensity ratio",
      "hypothesis": "For long-lag origins the parent's 42-day guard discards the current season's YoY level. If the latest available season is systematically higher or lower than the same date last year, a shrunk cross-season ratio applied to the prior-year target analogue should improve the 161-203 day origins.",
      "rationale": "long_lag has target 2024-11-16 with last observation 2024-04-27=266 while 2023-04-29=137, but the parent's proximity guard would return plain A=652; the roughly 2x spring level shift is available information the parent discards.",
      "implementation_instructions": "Read task.json and history.csv; parse dates, sort ascending. Use calendar days. If no rows, write 0.0. find(x)=exact admissions at x, else nearest within 14 days (ties earlier), else None. A=find(T-364 days); if None, A=median(admissions), if no history 0.0. Let (v,d)=last row and lag=(T-d).days. If lag<=42: e=find(d-364 days); if e is not None and e>0: pred=A*clamp(v/e,0.2,5.0); else pred=A. If lag>42: e=find(d-364 days); if e is not None and e>0: raw=v/e; scale=0.5+0.5*raw; scale=clamp(scale,0.5,2.0); pred=A*scale; otherwise pred=A. Make pred finite and nonnegative, then write JSON with key prediction and value pred.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "T=2024-11-16; lookup 2023-11-18 gives A=652; last 2024-04-27=266 maps to 2023-04-29=137; lag=203 so shrunk cross-season branch outputs 652*0.5*(1+266/137) ~959."
      }
    }
  ]
}