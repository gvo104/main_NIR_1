{
  "directions": [
    {
      "title": "Short-lag persistence for fresh targets",
      "hypothesis": "For the 28 origins with 14-day gaps, the latest released admission is a current-season signal that the parent's 52-week analogue discards. Using persistence for gap<=60 should lower MAE on short-lag origins, especially when the current season differs from the same week last year.",
      "rationale": "Fixed short_lag shows latest 2024-11-09=142 while the 52-week analogue 2023-11-25=459, and ancestor n000 persistence had lower MAE 525.77 than n001 896.86 and parent 911.69.",
      "implementation_instructions": "Read task.json and history.csv; sort by date and keep only date<=issue_date. If no rows remain, write 0. Compute last_date and gap=(target_end_date-last_date).days. If gap<=60, set forecast to the last row's admissions if it is finite and >=0; otherwise use the overall median of admissions, or 0 if that median is unavailable. If gap>60, keep the parent's stale multi-year same-week median branch unchanged. No division is used. If the last admissions value is missing or nonfinite, use the overall median; if history is empty, output 0. Write a finite nonnegative prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "gap is 14, so the gap<=60 branch fires; latest released row 2024-11-09 has admissions 142, so prediction is 142 rather than the 2023-11-25 analogue value 459."
      }
    },
    {
      "title": "Stale-target season-scale from latest prior-year ratio",
      "hypothesis": "For long-lag origins, the parent's multi-year same-week median captures seasonal phase but discards current-season level. Rescaling that seasonal median by the latest valid same-week-last-year ratio, clipped to 0.5-1.5, should improve the 7 long-lag origins while limiting single-week ratio noise.",
      "rationale": "Fixed long_lag shows latest 2024-04-27=151, prior-year same week 2023-04-29=26, and prior-year target anchor 2023-11-18=360; the ratio 151/26 is current-season information not used by the parent's stale median.",
      "implementation_instructions": "Use the parent pipeline and replace only the gap>60 branch. Build the same multi-year same-week candidate set as the parent: rows within 7 days of target_end_date-364*k for k=1,2,... while anchor>=first history date; base=median of those admissions. If no candidates exist, fall back to the parent's short-branch logic. For scale, scan history from latest backward: for each date d, find the nearest row to d-364 within 14 days (ties choose earlier date). If that prior admissions value is >0, set ratio=d_admissions/prior_admissions, clip it to [0.5,1.5], use it as scale, and stop. Ignore zero denominators; if no valid ratio is found, scale=1.0. Forecast=max(0, base*scale); if not finite, write 0. Keep the gap<=60 branch as in the parent. Fallbacks: empty history -> 0; no seasonal candidates -> parent logic; no valid ratio -> scale 1; zero prior denominators ignored.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "gap is 203>60; latest valid ratio is 151/26 clipped to 1.5, so prediction is 1.5 times the median of history rows within 7 days of 2024-11-16-364*k; 2023-11-18=360 makes that candidate set nonempty."
      }
    }
  ]
}