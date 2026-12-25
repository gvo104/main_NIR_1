{
  "directions": [
    {
      "title": "Short-lag seasonal growth scaling",
      "hypothesis": "For gap <= 28 days, multiplying the last released level by the last-year target/last-year last-week ratio should reduce MAE on the 28 short-lag origins when the seasonal curve is rising or falling, because it uses calendar history that the parent persistence branch discards.",
      "rationale": "In short_lag, the parent would output 55 from 2024-11-09, while the supplied calendar rows show the last-year path from 88 on 2023-11-11 to 178 on 2023-11-25, a two-week seasonal increase that the current short-lag branch ignores.",
      "implementation_instructions": "Read task.json for target_end_date and issue_date and history.csv. Filter history to date <= issue_date, sort by date, and if empty or the last admissions value is nonfinite write 0. Let last_date and last_val be the final row. gap = target_end_date - last_date. If gap <= 28 days: ly_target = target_end_date - 364 days and ly_last = last_date - 364 days. Choose the closest available row to ly_target and the closest available row to ly_last, with tie broken by earlier date. If either row is missing or more than 28 days from its anchor, set pred = last_val. If last_val == 0, set pred = 0. Otherwise, if the ly_last value is > 0, ratio = ly_target value / ly_last value; if 0.25 <= ratio <= 4.0 set pred = last_val * ratio, else set pred = last_val. If the ly_last value is <= 0, set pred = last_val. If gap > 28 days, keep the parent long-lag rule unchanged: seasonal_val = closest row to target_end_date - 364 days; if both seasonal_val and last_val are positive use sqrt(seasonal_val * last_val); if exactly one is positive use the positive value; otherwise use 0. If seasonal_val is missing or nonfinite, fall back to last_val. Clamp to a finite value >= 0 and write prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap 14 <= 28, short branch; last-year last=88, last-year target=178, ratio=2.0227 within cap, prediction=55*178/88=111.25."
      }
    },
    {
      "title": "Long-lag seasonal target with missing-value guard",
      "hypothesis": "For gap > 28 days, using the last-year same-calendar value directly should reduce repeated stale-level predictions and reduce MAE relative to the parent's geometric mean, especially for the 7 long-lag origins where the latest observation is 5-6 months old.",
      "rationale": "Ancestor n001 with persistence plus seasonal-naive fallback scored 349.74, better than n005/n028 at 356.90, indicating the long-lag geometric blend is not helping; long_lag shows a stale last value 163 on 2024-04-27 and a last-year target candidate 123 on 2023-11-18.",
      "implementation_instructions": "Read task.json for target_end_date and issue_date and history.csv. Filter history to date <= issue_date, sort by date, and if empty or the last admissions value is nonfinite write 0. Let last_date and last_val be the final row. gap = target_end_date - last_date. If gap <= 28 days, keep the parent short branch pred = last_val. If gap > 28 days: t_ly = target_end_date - 364 days. Select the closest history row to t_ly, with tie broken by earlier date. If no row exists or the closest row is more than 28 days from t_ly, fall back to pred = last_val. Let seasonal_val be that row's admissions. If seasonal_val is finite and > 0, set pred = seasonal_val; otherwise set pred = last_val. Clamp to a finite value >= 0 and write prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap 203 > 28, long branch; closest to 2023-11-16 is 2023-11-18 with value 123, so prediction=123.0 rather than the parent's sqrt(123*163)."
      }
    }
  ]
}