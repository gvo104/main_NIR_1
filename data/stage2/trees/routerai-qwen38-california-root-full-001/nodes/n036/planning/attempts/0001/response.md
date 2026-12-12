{
  "directions": [
    {
      "title": "Target-phase prior-year interpolation for long lag",
      "hypothesis": "For the 7 long-lag origins, the target week can be forecast from the exact or interpolated prior-year target week scaled by a phase-specific ratio of that prior-year phase to the same phase two years earlier. This should lower MAE on those origins and break repeated predictions by making both the anchor and ratio depend on target_end_date, while avoiding noisy off-season ratios.",
      "rationale": "Selected parent shares the MAE of n007 and the diagnostic is repeated_predictions; the long_lag fixed input has an exact 364-day target row 2023-11-18=360 and a spring low 2023-04-29=26 that a whole-season ratio may distort.",
      "implementation_instructions": "Standalone program: read ./input/task.json and ./input/history.csv; sort by date; write ./working/prediction.json. If n=0 predict 0. Compute last_date, last_value, lag=(target_end_date-last_date).days. If lag<=28 keep the parent short branch: fit OLS on day offsets of the last min(6,n) rows; if finite slope>0 output max(0,0.5*trend+0.5*last_value), else last_value; if n<3 or exception use last_value. If lag>28: target_prior=target_end_date-364 days. Anchor: if an exact history date exists use its value; else linearly interpolate between nearest before/after dates within 42 days; if one side exists use it; if none use nearest overall; if none use median of values within 42 days of target_prior; else median all values; else 0. Phase ratio: let phase_dates be history dates within 42 days of target_prior. For each phase date d with value v, find a history date within 7 days of d-364 days; if matched value u>0 add v/u. If at least 2 ratios exist, ratio=median clamped to [0.5,2.0]; else ratio=1. prediction=anchor*ratio; if nonfinite or negative set 0 and clip to 10000. Fallbacks skip zero denominators and missing anchors; deterministic and runtime trivial for n<=138.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "lag=203 enters the >28 branch; the exact 364-day target is 2023-11-18=360, while 2023-04-29=26 is a spring low outside the November target phase, so the forecast anchors to 360 and is not persistence 151."
      }
    },
    {
      "title": "Seasonal-ratio short-lag nowcast",
      "hypothesis": "For the 28 short-lag origins, the prior-year target week scaled by the median of the last 4 recent-to-prior-year weekly ratios should outperform the 6-week additive trend when recent values are noisy but seasonally informative. Expected benefit is concentrated on the short-lag origins that dominate the MAE.",
      "rationale": "The short_lag fixed input contains exact 364-day pairs 2024-11-23 to 2023-11-25=459 and 2024-11-09 to 2023-11-11=231, providing a local seasonal ratio and target anchor that the parent short-lag trend discards.",
      "implementation_instructions": "Standalone program: read ./input/task.json and ./input/history.csv; sort by date; write ./working/prediction.json. If n=0 predict 0. Compute last_date, last_value, lag=(target_end_date-last_date).days. If lag<=28: target_prior=target_end_date-364 days. Anchor: exact history date if present; else interpolate between nearest before/after within 42 days; else nearest overall; else last_value. Ratios: for the last min(4,n) rows, ref=row_date-364 days; find a history date within 7 days of ref; if matched prior value>0 add row_value/prior_value. If any ratios exist, ratio=median clamped to [0.5,2.0]; else ratio=1. seasonal=anchor*ratio; prediction=0.5*last_value+0.5*seasonal. If lag>28 retain a parent-style long branch: compute baseline=50 if n<20 else 10th percentile, current/prior contiguous blocks above baseline, matched point ratios with zero denominators skipped, median ratio clamped to [0.5,2.0], prior-year target nearest within 7 days of target_end_date-364 days, prediction=prior_year_value*ratio with fallbacks prior_year_value, median current block*ratio, median all values, 0. Clip all predictions to [0,10000]; nonfinite to 0. Deterministic and fast.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "lag=14 enters the <=28 branch; exact 364-day pairs 2024-11-23 to 2023-11-25=459 and 2024-11-09 to 2023-11-11=231 make the seasonal-ratio path active, so the forecast is positive and not equal to persistence 142."
      }
    }
  ]
}