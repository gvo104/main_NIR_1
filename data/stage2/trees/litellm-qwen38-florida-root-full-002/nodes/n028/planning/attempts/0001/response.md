{
  "directions": [
    {
      "title": "Repair short-lag branch to use scaled seasonal analogue",
      "hypothesis": "When the last released observation is within 42 days of target_end_date, the recent value V relative to its last-year value E should adjust the annual analogue; fixing the lag test should recover n005's better behavior and reduce MAE on the 28 short-lag origins whenever V/E differs from 1.",
      "rationale": "Parent code computes L - lookup_date = 350 days for short_lag, so its >42 test always chooses raw A; this makes its MAE 667.2857 repeat n001 instead of n005's 369.158.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates and keep only date <= issue_date. If df is empty, write 0.0; if fewer than 8 rows, write max(0, median admissions). Compute lookup = target_end_date - 364 days. Find A by exact date, else nearest within 14 days, else median. Let L be last date and V last admissions; data_lag = (target_end_date - L).days. If data_lag <= 42, compute L_ly = L - 364 days and find E exact or nearest within 14 days. If E found, E > 0, and abs(L_ly - lookup) <= 42, forecast = A * clamp(V/E, 0.2, 5.0); else forecast = A. If data_lag > 42, forecast = A. Clamp to nonnegative and write {'prediction': forecast} to ./working/prediction.json. No training, no network.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "data_lag=14 so short branch; A=701 from 2023-11-25, E=462 from 2023-11-11, V=347 from 2024-11-09, scale=347/462, forecast about 526.5, not raw 701."
      }
    },
    {
      "title": "Bounded 10% recency correction for long-lag annual analogue",
      "hypothesis": "For long-lag origins with data_lag > 42, a small 10% pull toward the latest observation V can reduce level bias while keeping the seasonal anchor A dominant; this should improve or at least safely diversify the 7 long-lag origins without n013's large spring-ratio errors.",
      "rationale": "n013's long-lag last-4 versus last-year ratio increased MAE from 369.158 to 580.438, showing aggressive current-season scaling is unsafe, while the parent discards V entirely for long-lag.",
      "implementation_instructions": "Read inputs and filter to date <= issue_date. Compute A by exact lookup = target_end_date - 364 days, else nearest within 14 days, else median. Let L be last date, V last admissions, data_lag = (target_end_date - L).days. If data_lag <= 42, use the intended scaled analogue: L_ly = L - 364 days; find E exact or nearest within 14 days; if E > 0 and abs(L_ly - lookup) <= 42, forecast = A * clamp(V/E, 0.2, 5.0), else A. If data_lag > 42 and V is finite, forecast = A + 0.10 * (V - A); if V is missing, use A. If A cannot be formed, use max(0, median admissions) or V if A is absent. Clamp to nonnegative and write JSON. Deterministic, no training.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "data_lag=203 so long branch; A=652 from 2023-11-18, V=266 from 2024-04-27, forecast=0.9*652+0.1*266=613.4, finite and between 266 and 652."
      }
    }
  ]
}