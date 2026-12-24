{
  "directions": [
    {
      "title": "Prior-year seasonal ratio for short-lag",
      "hypothesis": "During seasonal transitions, the ratio of the current observation to the prior year's same-week value captures interannual intensity. Scaling the prior year's target-week value by this ratio yields a forecast that incorporates both seasonal shape and current-year severity, outperforming raw 6-week OLS extrapolation which ignores seasonality entirely.",
      "rationale": "The parent's short-lag branch (28 of 35 origins) uses only the last 6 raw observations for OLS, discarding all seasonal structure. In the short_lag case, the last 6 values (287, 261, 548, 1070, 1440, 2516) show rapid onset; the OLS slope (~434/week) extrapolates to ~2975 at target, but the prior year's target-week value (4387) scaled by the ratio 2516/2776≈0.906 gives ~3975, reflecting that the season is still well below last year's peak trajectory.",
      "implementation_instructions": "Read history.csv and task.json. Compute w = (target_end_date - last_obs_date).days/7. If w <= 4 (short-lag branch): (1) Determine the ISO week of last_obs_date. For each prior calendar year in history, compute the Saturday of that ISO week using the same saturday_of_iso_week logic as the parent. Find the closest history date within 7 days; take the most recent such year as 'prior_year'. (2) Compute ratio = last_obs_value / prior_year_same_week_value. Fallback: if no prior-year match found (distance > 7 days or value is 0), fall back to the parent's shrunken OLS (0.5*last_val + 0.5*trend_pred). (3) Determine the ISO week of target_end_date. Find the prior year's Saturday for that ISO week; find the closest history date within 7 days. (4) prediction = prior_year_target_value * ratio. Clip to >= 0. If the prior-year target-week match is not found, fall back to the parent's shrunken OLS. For w > 4 (long-lag branch), retain the parent's multi-year same-week average unchanged. Write finite JSON to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"],
        "expected": "Enters prior-year ratio branch: ratio = 2516/2776 ≈ 0.906, prediction ≈ 4387 * 0.906 ≈ 3975 (within ±50 of 3975)"
      }
    },
    {
      "title": "Multi-year seasonal target-week average blended with last observation",
      "hypothesis": "The multi-year average of the target ISO week across all available prior years provides a robust seasonal level estimate. Blending this with the last observation (weight 0.3 on seasonal, 0.7 on last) captures both the expected seasonal magnitude and the current year's actual level, reducing error from either pure persistence or pure seasonal extrapolation.",
      "rationale": "The parent's short-lag branch has no seasonal component at all, relying solely on a 6-week raw trend. In the short_lag case, the prior year's target-week value is 4387 (from 2023-11-25), while the last observation is 2516. A 0.7/0.3 blend gives 0.7*2516 + 0.3*4387 ≈ 3077, which anchors the forecast to the expected seasonal peak while respecting that this year is running below last year. This is mechanistically distinct from the parent's OLS extrapolation and from Direction 1's ratio approach.",
      "implementation_instructions": "Read history.csv and task.json. Compute w = (target_end_date - last_obs_date).days/7. If w <= 4 (short-lag branch): (1) Determine the ISO week of target_end_date. For each distinct calendar year in history, compute the Saturday of that ISO week (same saturday_of_iso_week logic). Find the closest history date within 7 days; collect its admissions value. (2) seasonal_avg = mean of all collected values. Fallback: if no values collected, use the parent's shrunken OLS. (3) prediction = 0.7 * last_obs_value + 0.3 * seasonal_avg. Clip to >= 0. For w > 4 (long-lag branch), retain the parent's multi-year same-week average unchanged. Write finite JSON to ./working/prediction.json. Deterministic, uses only stdlib + numpy + pandas.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25"],
        "expected": "Enters seasonal-blend branch: seasonal_avg includes 4387 (from 2023-11-25) and possibly the 2022 same-week value; prediction = 0.7*2516 + 0.3*seasonal_avg, which is between 1761 and 3077 depending on how many years match"
      }
    }
  ]
}