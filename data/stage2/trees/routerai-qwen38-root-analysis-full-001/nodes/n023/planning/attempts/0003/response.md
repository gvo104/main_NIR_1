{
  "directions": [
    {
      "title": "Damped seasonal-ratio short-lag forecast",
      "hypothesis": "When target_lag_days <= 14 and recent weeks are in a seasonal ramp, projecting the last value along the prior-year two-week shape reduces persistence bias; a 50% blend with the last value limits noise. Expected benefit on short-lag origins near fall/winter transitions.",
      "rationale": "Parent discards the prior-year seasonal progression for short-lag origins. In short_lag, recent_rows rise 261 to 2516, while calendar_rows give 2023-11-11=2776 and 2023-11-25=4387, a 14-day growth factor of 1.58, showing a usable one-year-ahead shape.",
      "implementation_instructions": "Read task.json and history.csv. If no rows predict 0; if one row predict it. Let last_date and last_val be the latest row. If (target_end-last_date).days <= 14, compute target_anchor=target_end-364d and recent_anchor=last_date-364d. Pick the closest row to each anchor within 35d; on ties pick the earlier date. If either is missing or recent_val<=0, predict last_val. Else ratio=clip(last_val/recent_val,0.5,2.0), scaled=target_val*ratio, and prediction=0.5*last_val+0.5*scaled. For target_lag>14, keep parent behavior: weighted up-to-3 inverse-distance annual analogue around target_end-364d, fallback median. Finalize as finite nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Short-lag branch: last row 2024-11-09 is 14d before target 2024-11-23. Nearest target-analogue is 2023-11-25 (4387); nearest recent-analogue is 2023-11-11 (2776). Ratio 2516/2776 is unclipped, so prediction=0.5*2516+0.5*4387*2516/2776=3246.06."
      }
    },
    {
      "title": "Exact annual analogue long-lag forecast",
      "hypothesis": "For target_lag_days>14, using the single closest row to target_end-364d may reduce average bias from mixing off-target weeks. It is a refinement of the parent's long-lag estimate, motivated by n004's lower aggregate MAE and by the availability of an exact anchor in long_lag.",
      "rationale": "The selected parent MAE 6237.83 is 2.26 above n004 6235.57, showing the multi-point long-lag change did not improve overall performance. In long_lag, the exact anchor row 2023-11-18 is available, so a single analogue avoids blending 2023-11-11 and 2023-11-25.",
      "implementation_instructions": "Read task.json and history.csv. If no rows predict 0; if one row predict it. Let last_date be latest row. If target_lag_days <=14, keep persistence using last value. Else anchor=target_end-364d. Select the single history row with minimum absolute date difference to anchor; if no rows exist, fallback to median of all admissions; if selected value is missing/nonfinite, use median. Predict the selected row's admissions. Finalize finite nonnegative. No denominator is used.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "Long-lag branch: last row 2024-04-27 is 203d before target 2024-11-16. Anchor target_end-364d is 2023-11-18, an exact available row with admissions 3422, so prediction=3422."
      }
    }
  ]
}