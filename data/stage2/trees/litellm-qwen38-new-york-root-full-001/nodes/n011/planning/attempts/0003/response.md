{
  "directions": [
    {
      "title": "Stabilize short-lag seasonal ratio",
      "hypothesis": "In the 28 origins with 14-28 day gaps, a one-week current/last-year ratio can be noisy or unstable when last-year counts are low. Shrinking that ratio toward 1 with the previous-week ratio and a unit prior, then keeping the parent's geometric mean with persistence, should reduce tail errors and lower MAE on short-lag origins.",
      "rationale": "short_lag shows 2024-11-09=55, 2023-11-11=88, and 2023-11-25=178; the parent's seasonal-ratio component is 178*(55/88)=111.25 and persistence is 55, so a less noisy ratio around 0.625-1.0 has a clear potential to improve the 2-week-ahead forecast.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates and keep date <= issue_date. If history is empty, write 0. Let last_date and last_val be final row. If (target_end_date-last_date).days <= 28: set target_last_year=target_end_date-364d and seasonal_val to admissions closest to that date; if missing, seasonal_val=last_val. Let recent_last_year be admissions closest to last_date-364d. If recent_last_year>0, last_ratio=last_val/recent_last_year, else last_ratio=1. Let prev_current be admissions closest to last_date-7d and prev_last_year closest to prev_current-364d; if prev_last_year>0, prev_ratio=prev_current/prev_last_year, else omit it. Build list [last_ratio, 1.0] and add prev_ratio if available; clip each to [0.25,4.0]; robust_ratio=median (average if even). seasonal_pred=seasonal_val*robust_ratio. prediction=sqrt(max(seasonal_pred,0)*max(last_val,1)). If nonfinite, fall back to last_val, then 0. For gap >28, keep parent seasonal-naive branch. Ensure finite nonnegative output.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Short-lag branch; with supplied values seasonal_val=178, last_val=55, recent_last_year=88, last_ratio=0.625; the unit prior makes robust_ratio <=1, so prediction is finite nonnegative and between 55 and 178."
      }
    },
    {
      "title": "Phase-ratio adjustment for long lag",
      "hypothesis": "For the 7 origins with 161-203 day gaps, pure seasonal naive discards the current season's intensity at a comparable phase. Scaling last-year target by a sqrt-shrunk, clipped ratio of current phase to last-year phase, then geometrically blending with seasonal naive, should reduce MAE when the current season is much stronger or weaker than last year.",
      "rationale": "long_lag shows 2024-04-27=163 while same phase last year 2023-04-29=37, but target last-year 2023-11-18=123; the parent long-lag branch would use only 123 and ignore the 163/37 phase mismatch.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates and keep date <= issue_date. If history is empty, write 0. Let last_date and last_val be final row. If (target_end_date-last_date).days > 28: target_last_year=target_end_date-364d; seasonal_naive=admissions closest to target_last_year; if missing, seasonal_naive=last_val. current_phase=last_val. phase_last_date=last_date-364d; phase_last_year=admissions closest to phase_last_date. If phase_last_year>0, raw_ratio=current_phase/phase_last_year, else raw_ratio=1. clip_ratio=clip(raw_ratio,0.25,4.0); phase_ratio=sqrt(clip_ratio). ratio_forecast=seasonal_naive*phase_ratio. prediction=sqrt(max(seasonal_naive,0)*max(ratio_forecast,0)). If nonfinite, fall back to seasonal_naive, then last_val, then 0. For gap <=28, keep parent short-lag branch. Ensure finite nonnegative output.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "Long-lag branch; seasonal_naive=123, current_phase=163, phase_last_year=37; raw ratio 163/37 clips to 4, sqrt shrink gives phase_ratio=2, so prediction=sqrt(123*246)=123*sqrt(2) approx 173.9."
      }
    }
  ]
}