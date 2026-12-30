{
  "directions": [
    {
      "title": "Holt-Winters ETS with 52-week seasonality",
      "hypothesis": "A parametric decomposition (level + additive trend + 52-week seasonal component) fitted on all available history will reduce MAE on short-lag origins by averaging the seasonal shape across all observations rather than relying on two single points. Expected benefit: lower variance in the seasonal estimate, particularly when individual seasonal reference points are noisy.",
      "rationale": "The parent uses exactly two seasonal reference points (seasonal_target at target-364, seasonal_recent at last_obs-364) to estimate the seasonal change. With 111 rows (~2.1 years of weekly data), a full 52-period seasonal decomposition is feasible and would pool information across all observations at each seasonal position, reducing sensitivity to noise in any single year's value at the reference week.",
      "implementation_instructions": "1. Read history.csv, sort by date. Reindex to weekly frequency (Saturday) using pd.date_range; fill any missing weeks (max gap is 7 days so at most 1 missing) via linear interpolation. 2. Read task.json for target_end_date. Compute lag = (target_end_date - last_obs_date).days. 3. If lag <= 14 AND n >= 104: fit statsmodels.tsa.holtwinters.ExponentialSmoothing(series, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated').fit(optimized=True). Forecast 2 periods ahead (14 days = 2 weeks). prediction = max(0, forecast[0]). 4. If lag <= 14 AND n < 104: fall back to parent's blend (0.5*median_last_4 + 0.5*seasonal_naive). 5. If lag > 14: fall back to seasonal naive = mean of rows within ±7 days of (target_end_date - 364 days); if none found, use last_obs_value. 6. Ensure prediction is finite and nonnegative. Fallback for zero denominators: not applicable (no division). Fallback for fitting failure (convergence error): catch exception and use seasonal naive.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "Model fits with 52 seasonal periods (n=111 >= 104), forecast(2) returns a finite positive value. The seasonal component for late November (week ~47) should be strongly positive given the flu season pattern visible in calendar rows (534 at 2023-11-25)."
      }
    },
    {
      "title": "Ratio-based (multiplicative) YoY seasonal adjustment",
      "hypothesis": "Replacing the parent's additive YoY change with a multiplicative ratio (last_obs * seasonal_target / seasonal_recent) better captures proportional seasonal acceleration when the current season's level differs from last year's. During a milder-than-last-year upturn, the additive approach over-predicts the absolute jump; the ratio scales the seasonal change proportionally to the current level.",
      "rationale": "In the short_lag case, last year's ratio at the target week relative to the reference week is 534/427 ≈ 1.25. The parent's additive gives 182 + 107 = 289, while the ratio gives 182 × 1.25 ≈ 228. When this year's season is tracking below last year (182 vs 427 at the same relative point), the multiplicative approach avoids over-projecting last year's absolute growth onto a lower base.",
      "implementation_instructions": "1. Read history.csv sorted by date. Read task.json for target_end_date. 2. Compute lag = (target_end_date - last_obs_date).days. 3. Compute seasonal_ref = target_end_date - 364 days; find closest row → seasonal_target. Compute last_year_recent_ref = last_obs_date - 364 days; find closest row → seasonal_recent, record distance. 4. If lag <= 14 AND distance <= 14 days AND seasonal_recent > 10: prediction = last_obs_value * (seasonal_target / seasonal_recent). 5. If lag <= 14 but seasonal_recent <= 10 or distance > 14: fall back to parent's blend (0.5 * median_last_4 + 0.5 * seasonal_naive_mean_pm7). 6. If lag > 14: prediction = mean of rows within ±7 days of seasonal_ref (or last_obs_value if none). 7. Ensure finite and nonnegative. Fallback for zero/near-zero denominator (seasonal_recent <= 10): use additive parent formula or seasonal naive.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "lag=14, seasonal_recent=427 > 10, so multiplicative branch activates: prediction = 182 * (534/427) ≈ 227.6, which is finite and nonnegative."
      }
    }
  ]
}