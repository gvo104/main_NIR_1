{
  "directions": [
    {
      "title": "Seasonal naive for long-lead branch",
      "hypothesis": "For origins with lag > 28 days (7 of 35), the target falls in peak flu season (November) while the last observation is from spring (April). Persistence (last_val ≈ 2337) ignores the strong seasonal signal. Using the observation nearest to target_end_date − 364 days captures the seasonal level directly, reducing MAE on those 7 origins from ~4000+ error to near-zero seasonal error.",
      "rationale": "The long_lag fixed input has last_val=2337 (2024-04-27) but target_end_date=2024-11-16; the calendar row 2023-11-18 shows 3422 admissions, a value far more representative of the November target than the spring endpoint.",
      "implementation_instructions": "In the long-lead branch (lag_days > 28), replace 'prediction = last_val' with: (1) Compute t52 = target_end_date - Timedelta(days=364). (2) Use dates.get_indexer([t52], method='nearest') to find the nearest observation; accept it if within 14 days of t52. (3) If found, prediction = that observation's value. (4) Fallback: if no observation within 14 days of t52, use last_val. The short-lead branch remains unchanged. Required inputs: history.csv (dates and admissions), task.json (target_end_date). No new packages needed.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18"],
        "expected": "Prediction equals 3422 (the value at 2023-11-18, the observation nearest to target_end_date 2024-11-16 minus 364 days), not the persistence value 2337 from 2024-04-27."
      }
    },
    {
      "title": "Revert short-lead numerator to last_val",
      "hypothesis": "The median-of-last-3 numerator (n039, MAE 7410.67) regressed versus the last_val numerator (n018, MAE 6349.60). During rapidly rising flu seasons, the median lags the current level, causing the scale factor to be clipped at its lower bound (0.5) and the prediction to undershoot. Using last_val directly gives a more accurate current-level estimate when the trajectory is steep.",
      "rationale": "In the short_lag case, recent values are 287, 261, 548, 1070, 1440, 2516 — a steep rise. The median of the last 3 is 1440, giving scale=1440/2776=0.519 clipped to 0.5, prediction=4387*0.5=2193. Using last_val=2516 gives scale=2516/2776=0.906, prediction=4387*0.906≈3976, which is far closer to the likely November peak.",
      "implementation_instructions": "In the short-lead branch (lag_days <= 28), change the numerator computation from 'num = float(np.median(values[-k:]))' where k=min(3,n) to 'num = float(values[-1])'. All other logic (finding y52, ylead, clipping scale to [0.5, 2.0], computing prediction = y52 * scale, fallback to last_val) remains identical. Required inputs: history.csv, task.json. No new packages. The long-lead branch is unchanged.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"],
        "expected": "Scale equals 2516/2776 ≈ 0.906 (not clipped), and prediction equals 4387 * 0.906 ≈ 3976, rather than the parent's clipped 4387 * 0.5 = 2193.5."
      }
    }
  ]
}