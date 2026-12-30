{
  "directions": [
    {
      "title": "Short-lag seasonal-ratio branch",
      "hypothesis": "For gap<=30 origins, the parent discards prior-year seasonal shape and uses only the last three rows. Replacing that with a prior-year seasonal-ratio estimate scaled by the latest week should lower MAE on the 28 14-day origins by using seasonal phase and current level.",
      "rationale": "The selected parent has MAE 658.01 while earlier seasonal-ratio ancestors had 360.65 and 380.23, and 28 of 35 validation origins are 14-day lag. In fixed short_lag, last three weeks 63,95,182 give weighted persistence 132.1, while prior-year anchors 534 and 427 provide a different seasonal estimate.",
      "implementation_instructions": "Keep input parsing and write one nonnegative prediction. Filter history to date <= min(issue_date, target_end_date). Compute gap_days=(target_end_date-last_date).days. For gap_days<=30, do not use weighted persistence; use the same seasonal-ratio routine as the long branch: target_anchor nearest to target_end_date-365, expanding search within 14 then 28 days; recent_anchor nearest to last_date-365, expanding search within 14 then 28 days; ratio=latest_admission/recent_anchor clipped to [0.1,5], with ratio=1 if recent_anchor<=0; prediction=max(0,target_anchor*ratio). Fallbacks: empty history ->0; one row ->that row; missing anchors after expansion ->overall median; keep the existing long branch unchanged.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "gap=14 triggers the short seasonal-ratio branch; nearest 365-day anchors are 534 on 2023-11-25 and 427 on 2023-11-11, so prediction=max(0,534*clip(182/427,0.1,5)), finite nonnegative, not 132.1."
      }
    },
    {
      "title": "52-week anchor alignment",
      "hypothesis": "For seasonal-ratio branches, a 365-day reference can land on a non-Saturday and let nearest-week selection choose an adjacent week. A 364-day 52-week offset preserves day-of-week and should reduce seasonal-phase noise, especially on the 7 long-lag origins.",
      "rationale": "Released history dates are Saturdays, and fixed long_lag shows 2024-11-16 is 364 days from 2023-11-18 (373) and 2024-04-27 is 364 days from 2023-04-29 (110). The parent uses 365-day references and lets nearest-week selection determine the seasonal phase.",
      "implementation_instructions": "Modify the seasonal-ratio routine used by the long branch, and by any short seasonal branch if present, to prefer 52-week alignment. For target_ref and recent_ref, form candidate offsets 364, 365, and 366. For each offset, find the nearest row within 14 days; select the candidate with the smallest date distance, tie to 364. If no candidate within 14 days, repeat with 28 days; if still none, use overall median. Keep latest_admission as numerator, ratio clipped [0.1,5], ratio=1 when denominator<=0, prediction=max(0,anchor*ratio). Fallbacks: empty history ->0; one row ->that row; missing anchor ->overall median.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap=203 triggers the long seasonal-ratio branch; 364-day offsets select 2023-11-18 (373) and 2023-04-29 (110), so prediction=max(0,373*clip(150/110,0.1,5)), finite nonnegative with positive denominator."
      }
    }
  ]
}