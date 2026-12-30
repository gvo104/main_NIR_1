{
  "directions": [
    {
      "title": "Single-point seasonal ratio (revert windowing)",
      "hypothesis": "The ±14-day windowing in the parent introduced noise by averaging over overlapping windows that are only 14 days apart for short-lag origins, breaking the natural persistence property. Reverting to single nearest prior-year data points restores cleaner seasonal signal and better approximates persistence for the 28 short-lag origins, expected to recover the ~20 MAE lost relative to n003.",
      "rationale": "n003 (single-point seasonal ratio) achieved MAE 360.65 while n009 (windowed, the parent) achieved 380.23 — a 20-point regression. The windowing merged two nearby seasonal anchors into a noisier ratio, degrading performance across both lag regimes.",
      "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date, filter to date <= target_end_date. 2. If df empty, prediction=0. 3. Compute target_ref = target_end_date - 365 days. Find the single row in df with date closest to target_ref (within ±14 days). If none within ±14, expand to ±28. If still none, use overall median of df. Call this target_anchor. 4. Compute recent_ref = last_date - 365 days. Find the single row in df with date closest to recent_ref (within ±14 days). If none within ±14, expand to ±28. If still none, use median of rows in the first 52 rows. Call this recent_anchor. 5. ratio = latest_admission / recent_anchor. If recent_anchor == 0, ratio = 1.0. Clip ratio to [0.1, 5.0]. 6. prediction = max(0, target_anchor * ratio). 7. Write to ./working/prediction.json. Required inputs: ./input/task.json, ./input/history.csv. Fallback for zero denominators: ratio=1.0. Fallback for missing prior-year data: use overall median.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2023-11-25", "2023-11-11"],
        "expected": "prediction > 182 (last observation) because prior-year target anchor (534 on 2023-11-25) exceeds prior-year recent anchor (427 on 2023-11-11), so the seasonal ratio scales the current level upward, yielding approximately 534*(182/427) ≈ 228."
      }
    },
    {
      "title": "Hybrid: persistence for short-lag, seasonal ratio for long-lag",
      "hypothesis": "For 14-day lag origins (28 of 35), the last observation is only 2 weeks before target and is the strongest predictor; seasonal adjustment adds unnecessary variance. For long-lag origins (7 of 35, gap 161-203 days), the current level is from a completely different season and the prior-year seasonal ratio is essential. An explicit 30-day threshold switch leverages this bimodal lag structure directly.",
      "rationale": "28 of 35 validation origins have exactly 14-day lag. In influenza hospital admissions, a 2-week gap means the epidemic curve has barely changed; the last observation (or mean of last 2) is near-optimal. The parent applies the same seasonal-ratio mechanism to all origins, adding noise to the majority short-lag cases.",
      "implementation_instructions": "1. Read task.json and history.csv as before. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days <= 30 (short-lag branch): take the last min(3, len(df)) observations. prediction = 0.5*last + 0.3*second_last + 0.2*third_last (if only 1 obs, prediction = that obs; if 2, use 0.6*last + 0.4*second_last). 4. If gap_days > 30 (long-lag branch): compute target_ref = target_end_date - 365; find nearest row within ±14 days (expand to ±28 if needed, else overall median) → target_anchor. Compute recent_ref = last_date - 365; find nearest row within ±14 days (expand to ±28, else first-year median) → recent_anchor. ratio = latest / recent_anchor (if recent_anchor==0, ratio=1.0), clipped [0.1, 5.0]. prediction = max(0, target_anchor * ratio). 5. Write to ./working/prediction.json. Fallback: if df has 1 row, prediction = that row's value regardless of gap. If long-lag branch has no prior-year data at all, prediction = mean of all df values.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2023-11-18", "2023-04-29"],
        "expected": "prediction > 300 (well above last observation of 150) because gap=203>30 triggers seasonal branch; prior-year target anchor (373 on 2023-11-18) divided by prior-year recent anchor (110 on 2023-04-29) gives ratio≈1.36, so prediction ≈ 373*(150/110) ≈ 509."
      }
    }
  ]
}