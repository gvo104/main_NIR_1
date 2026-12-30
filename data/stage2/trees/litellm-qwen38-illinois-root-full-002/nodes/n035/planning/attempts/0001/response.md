{
  "directions": [
    {
      "title": "Damped Ratio for Long Lag",
      "hypothesis": "Replacing the multi-year seasonal average with the damped ratio for long-lag origins will reduce MAE because it incorporates the current season's level (last_obs), which the multi-year average discards. The damped ratio scales the current level by the expected seasonal change, making it responsive to whether the current season is stronger or weaker than past years.",
      "rationale": "Ancestor n016 (damped ratio for all lags, MAE 264.84) outperformed n035 (multi-year average for long lag, MAE 275.80) by 11 points. The only code difference between them is the long-lag branch, directly implicating the multi-year average as the source of regression on the 7 long-lag origins.",
      "implementation_instructions": "In the else branch (target_lag_days > 30), replace the multi-year seasonal average with the same damped ratio formula used in the short-lag branch. Steps: (1) Compute analogue_target_date = target_end_date - 365 days; find the closest observation (no distance cap needed here since history spans multiple years). (2) Compute analogue_last_date = last_date - 365 days; find the closest observation. (3) If both are found and analogue_at_last > 5: ratio = analogue_at_target / analogue_at_last; prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0)). (4) Fallback: if either analogue is not found or analogue_at_last <= 5, prediction = last_obs. Required inputs: history.csv, task.json (same as parent). No new dependencies.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2023-04-29"],
        "expected": "Enters damped ratio branch (not multi-year average); analogue_at_target=72 (2023-11-18), analogue_at_last=19 (2023-04-29), ratio=72/19>5 so formula applies; prediction=86*(1+0.5*(72/19-1))≈206"
      }
    },
    {
      "title": "Bounded Seasonal Ratio",
      "hypothesis": "Capping the seasonal ratio at 3.0 prevents over-prediction when the base analogue value is very small (early or late season when admissions are near zero), reducing MAE on origins where the uncapped ratio would be inflated by a noisy low denominator.",
      "rationale": "In the long_lag case, the ratio 72/19≈3.79 is inflated by a low base value of 19 admissions in late April (end-of-season noise). When the denominator is small, the ratio is unreliable and a cap provides a safeguard against extreme extrapolation that would increase absolute error.",
      "implementation_instructions": "In the damped ratio formula (short-lag branch, target_lag_days <= 30), after computing ratio = analogue_at_target / analogue_at_last, apply ratio = min(ratio, 3.0) before using it in the prediction formula. All other logic remains unchanged: if analogue_at_last <= 5, fall back to persistence (last_obs). Required inputs: history.csv, task.json (same as parent). No new dependencies. The cap value 3.0 was chosen as a conservative bound that allows moderate seasonal growth while preventing extreme extrapolation from low-base ratios.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2023-11-11"],
        "expected": "ratio = 102/54 ≈ 1.89 < 3.0, cap not triggered; prediction = 34*(1+0.5*(102/54-1)) ≈ 49, same as parent (verifies no behavioral change when ratio is within bounds)"
      }
    }
  ]
}