{
  "directions": [
    {
      "title": "Restore short-lag last-observation persistence",
      "hypothesis": "For gap <= 28 days, the last released week is the most reliable current-season level; removing the parent's 50/50 prior-year ratio should reduce MAE on the 28 short-lag origins, especially when current and prior-year reference weeks differ.",
      "rationale": "n017, which used last-observation short-lag with the parent's ±28-day long-lag window, had MAE 522.375; n037 added the short-lag ratio and MAE rose to 543.955.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date; sort history by date. If history is empty, write 0.0. Let last_date and last be the final row. Compute gap_days=(target_end_date-last_date).days. If gap_days <= 28, set prediction=last. If gap_days > 28, retain the parent long-lag logic: analogue=target_end_date-364 days; prediction=mean of admissions for rows within ±28 days of analogue; if no such rows and at least 4 rows exist, use median of last 4; if fewer rows, use last. If no rows, use 0.0. Clip to nonnegative; if nonfinite, use last if finite else 0.0. Deterministic, no training.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "2024-11-23 is 14 days after last row 2024-11-09 (142), so the short branch is taken and prediction is exactly 142, ignoring 2023-11-25 (459) and 2023-11-11 (231)."
      }
    },
    {
      "title": "Long-lag closest prior-year week analogue",
      "hypothesis": "For gap > 28 days, the prior-year week closest to target_end_date-364 is the most specific seasonal analogue; replacing the parent's ±28-day mean with a 7-day closest match should reduce long-lag error by excluding off-peak weeks, with effect visible on the seven long-lag origins.",
      "rationale": "n017's ±28-day long-lag window scored 522.375, worse than n007's ±14-day window at 516.045, and fixed long_lag has an exact prior-year match at 2023-11-18 (360) for target_end_date-364.",
      "implementation_instructions": "Read inputs and sort history. If empty, write 0.0. Let last_date/last be final row. If gap_days <= 28, keep parent short-lag unchanged: target_analogue=target_end_date-364, ref_analogue=last_date-364, closest row within 7 days for each; if both found, ref_admissions >= 5, and 0.25 <= last/ref <= 4.0, prediction=0.5*last + 0.5*target_value*(last/ref); else last. This avoids zero denominators. If gap_days > 28, analogue=target_end_date-364; select closest row within 7 days, tie earliest; if found, prediction=its admissions. If not, fallback to mean of rows within ±14 days of analogue; if none and at least 4 rows, median of last 4; if fewer, last; if none, 0.0. Clip to nonnegative; if nonfinite use last if finite else 0.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap from 2024-04-27 to 2024-11-16 is 203, so long branch; target_end_date-364 is 2023-11-18 with admissions 360, so prediction is 360, not last 151 or 2023-04-29 (26)."
      }
    }
  ]
}