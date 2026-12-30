{
  "directions": [
    {
      "title": "52-week seasonal ratio forecast",
      "hypothesis": "Flu admissions are strongly annual. Scaling the previous-year target-week value by the current last observation divided by its previous-year counterpart uses the seasonal calendar and recent intensity. It should reduce MAE on the 28 fourteen-day origins when the season is building and on the 161-203-day origins where the same stale spring last observation is repeated across targets.",
      "rationale": "The ancestor path is two last-observation baselines with the same 275.23 MAE and diagnostic repeated_predictions. In short_lag, last 2024-11-09=34, its 52-week counterpart 2023-11-11=54, and target 2023-11-25=102 show a seasonal jump that naive 34 discards.",
      "implementation_instructions": "Read ./input/task.json and history.csv; parse date, sort, keep date <= issue_date. Build a date-to-admissions map. Let t=target_end_date, d_last=max date, y_last=value[d_last]. Find y_t364 at t-364 days and y_dlast364 at d_last-364 days; if exact missing use nearest within 3 days, else absent. If y_t364 exists: if y_dlast364 exists and >0, pred=y_t364*y_last/y_dlast364; if y_dlast364 is 0 or missing, pred=y_t364. If y_t364 missing: pred=y_last if y_last exists else 0. If pred is NaN, Inf, or <0, set 0. Write prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Takes seasonal-ratio branch and writes 102.0*34.0/54.0 = 64.2222222222 (finite nonnegative)."
      }
    },
    {
      "title": "Gap-aware seasonal Ridge model",
      "hypothesis": "A learned gap-aware linear model can combine previous-year target, last available value, last previous-year value, and availability gap. It should lower MAE by using multi-year seasonal lag relationships, especially for the seven 161-203-day origins, while a fallback preserves the parent's success if training is insufficient.",
      "rationale": "Long_lag has 83 rows spanning two seasons and shows 2024-04-27=86, 2023-11-18=72, and 2023-04-29=19. The parent would repeat 86 and discard the prior-year target and last-year spring value. The released validation lags (14 and 161-203 days) support gap-aware training.",
      "implementation_instructions": "Read inputs; parse dates, sort, keep <= issue_date; map date->value. Last_date=max date; gap=(target_end-last_date).days. Test features: x_last=value[last_date] or 0; x_t364=value[target_end-364] or 0; x_last364=value[last_date-364] or 0; x_gap=gap/7. If x_t364 is missing, use fallback. Training: for each historical target date d and each L in {14,161,168,175,182,189,196,203}, if d-L and d-364 exist (exact or nearest within 3 days), use y=value[d] and features value[d-L], value[d-364], value[d-L-364] or 0, L/7. Use only rows <= d-L, matching the simulated horizon. Fit sklearn.linear_model.Ridge(alpha=1.0) if at least 20 examples; otherwise fallback. Predict, replace nonfinite with fallback, clip to 0. Fallback: if x_t364 exists use it; elif x_last exists use x_last; else 0. If a ratio fallback is used and last364=0, do not divide and use x_t364 or x_last. Ridge is deterministic; runtime is small.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "Enters Ridge branch (training count >=20) and uses test features target_prev 2023-11-18=72, last 2024-04-27=86, gap 203, last_prev 2023-04-29=19; writes finite nonnegative."
      }
    }
  ]
}