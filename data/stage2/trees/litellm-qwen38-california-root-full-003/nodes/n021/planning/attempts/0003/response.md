{
  "directions": [
    {
      "title": "YoY seasonal ratio for 14-day origins",
      "hypothesis": "When last_date is 7-21 days before target (28 of 35 origins), latest admissions and the prior-year ratio over the same calendar gap are more responsive than Holt-Winters. Forecast latest value * prior_target/prior_last; expected lower MAE when the current season is rising or falling faster than the historical average.",
      "rationale": "Parent MAE 475.6 is dominated by 14-day origins; short_lag has 2024-11-09=142, target 2024-11-23, and prior-year 2023-11-11=231 to 2023-11-25=459, a same-gap ratio near 1.99.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort, and keep rows with date <= issue_date. Let last_date be latest date, n row count, target_lag_days=(target_end_date-last_date).days. If 7 <= target_lag_days <= 21: v_last=last value; v_pt=admissions closest to target_end_date-364 within 21 days; v_pl=admissions closest to last_date-364 within 21 days. If v_pt and v_pl exist and v_pl>0, prediction=v_last*clip(v_pt/v_pl,0.5,3.0). If v_pl<=0, use v_pt if v_pt>0. If the branch returns no finite value or target_lag_days is outside 7-21, use fallback: if n>=104 fit Holt-Winters additive 52-week seasonal, damped trend, on the released series and forecast max(1, round(target_lag_days/7)) weekly steps; if HW fails, use weighted lookup for k=1,2,3 averaging observations within ±21 days of target_end_date-k*364 with weights exp(-0.5*k); if none, overall mean. Clip to finite nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "Enters YoY-ratio branch; prediction finite nonnegative and >142 because latest 142 is scaled by 459/231."
      }
    },
    {
      "title": "Level-shifted prior-year seasonal lookup",
      "hypothesis": "For long-lag origins (161-203 days, 7 of 35), the current partial season can indicate a level shift before the target season. Add latest observation minus the same calendar date last year to the prior-year target-week value; expected lower long-lag MAE when the current season is already above or below last year.",
      "rationale": "long_lag has stale last date 2024-04-27=151, matching prior 2023-04-29=26, and prior target 2023-11-18=360; the parent lookup discards the 151-vs-26 level difference.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort, keep date <= issue_date. Let last_date, n, target_lag_days=(target_end_date-last_date).days. If target_lag_days >=91: prior_target=value closest to target_end_date-364 within 21 days; prior_same=value closest to last_date-364 within 7 days; current=last value. If prior_target and prior_same exist: shift=current-prior_same; if prior_target>0 clip shift to [-0.75*prior_target,0.75*prior_target]; prediction=prior_target+shift. If target_lag_days<91 or the level-shift branch returns no finite value, use fallback: if n>=104 fit Holt-Winters additive 52-week seasonal, damped trend, forecast max(1, round(target_lag_days/7)) weekly steps; if HW fails, use weighted lookup k=1,2,3 within ±21 days of target_end_date-k*364 weights exp(-0.5*k); if none, overall mean. Clip to finite nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "Enters level-shift branch; 2023-11-18=360 is prior_target, 2023-04-29=26 is prior_same, 2024-04-27=151 is current, so prediction finite nonnegative and >360."
      }
    }
  ]
}