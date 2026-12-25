{
  "directions": [
    {
      "title": "Damped prior-year seasonal index for short lags",
      "hypothesis": "For the 28 validation origins with a 14-day observation lag, the parent's persistence branch discards the prior-year week-over-week change from the last observed week to the target week. Multiplying the latest admission count by a damped ratio of the prior-year target week to the prior-year week aligned with the last observation should reduce MAE when flu admissions are ramping or decaying, and it makes adjacent-origin forecasts depend on target-date-specific prior-year values instead of repeated persistence. Fallbacks preserve the parent behavior when prior-year references are missing or zero.",
      "rationale": "The fixed short_lag case shows last 2024-11-09=55, prior-year target 2023-11-25=178, and prior-year last 2023-11-11=88, giving a ratio near 2.0 in the same seasonal phase, so a short-lag ratio is well aligned unlike the long-lag ratio used in ancestor n015.",
      "implementation_instructions": "Standalone deterministic program: read ./input/task.json and ./input/history.csv; parse date; keep only rows with date <= issue_date. If history is empty, write 0. Compute last_date=max(date), last=admissions at last_date, lag=(target_end_date-last_date).days. Define helper closest(date, max_days=7): return admissions of the nearest row within max_days, earliest on tie, else None. If lag<=21: t=closest(target_end_date-364d); l=closest(last_date-364d). If last==0: prediction=t if t is not None and t>0 else 0. Else if t is None: prediction=last. Else if l is None or l<=0: prediction=t if t>0 else last. Else ratio=t/l; if nonfinite ratio=1; clip ratio to [0.25,4.0]; adj=1+0.5*(ratio-1); prediction=last*adj. If lag>21: p=closest(target_end_date-364d); if p is not None prediction=p else use the value nearest to target_end_date-364d by absolute date, or 0 if no rows. Clamp prediction to >=0, replace nonfinite with 0, and write the required prediction JSON file. Do not use network or randomness.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "lag=14<=21; 2023-11-25=178 and 2023-11-11=88 are found, ratio=178/88, so prediction is finite positive approx 83.1, not the unchanged persistence value 55."
      }
    },
    {
      "title": "Local median prior-year analogue for long lags",
      "hypothesis": "For the seven origins with 161-203-day lags, the parent uses one prior-year week and, if absent, a global median that can create repeated constant forecasts. Taking the median of prior-year admissions in a small calendar window around target_end_date-364, then expanding the window, using a target-month median, and finally the nearest target-specific analogue should reduce single-week noise and prevent repeated predictions while preserving the intended seasonal-naive phase.",
      "rationale": "The fixed long_lag case has last 2024-04-27=163, target 2024-11-16, lag 203, and prior-year target 2023-11-18=123; the stale April value is in a different seasonal phase and the ancestor n015 ratio correction had a worse aggregate score, so the current stale level should not multiply the November analogue.",
      "implementation_instructions": "Standalone deterministic program: read ./input/task.json and ./input/history.csv; parse date; keep only rows with date <= issue_date. If history is empty, write 0. Compute last_date=max(date) and lag=(target_end_date-last_date).days. If lag<=21, prediction=last to retain the parent short-lag branch. If lag>21: t_prior=target_end_date-364d. For window in 7,14,28 days: collect admissions whose date is within +/-window of t_prior; if nonempty, prediction=median of those admissions and stop. If no candidate in 28 days, collect admissions in the same calendar month and year as t_prior; if nonempty, prediction=median. If still none, prediction=value of the nearest observation to t_prior by absolute date difference; if no observations, 0. Do not use last or any last/prior ratio. Clamp prediction to >=0, replace nonfinite with 0, and write the required prediction JSON file.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "lag=203>21; t_prior=2023-11-18=123 is within 7d, so the 7-day local-median branch is taken; if it is the only candidate the forecast is exactly 123, and it is finite nonnegative and not driven by 2024-04-27=163 or 2023-04-29=37."
      }
    }
  ]
}