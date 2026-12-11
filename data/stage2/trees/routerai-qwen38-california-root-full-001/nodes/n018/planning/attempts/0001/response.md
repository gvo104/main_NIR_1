{
  "directions": [
    {
      "title": "Fix Timedelta overflow in long-lag branch",
      "hypothesis": "The parent's logic (persistence for short-lag, prior-year seasonal for long-lag) is sound but crashes on pd.Timedelta(days=10**6) which exceeds pandas' max Timedelta (~106751 days). Replacing the sentinel with a valid large value or filtering to finite rows before date comparison will let all 35 origins complete. Expected effect: recovers the parent's intended MAE, which should beat n000 (525.77) because the 7 long-lag origins get a seasonally-appropriate forecast (~300-400) instead of a stale spring value (~150).",
      "rationale": "The error trace shows pd.Timedelta(days=10**6) overflows on line 82. The 28 short-lag origins (lag=14) already use the correct persistence branch; only the 7 long-lag origins (lag=161-203) hit the buggy code path. Fixing this unblocks the full 35-origin evaluation.",
      "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv as before. Sort by date, coerce admissions to numeric. 2. If n==0 or no finite admissions, write 0. 3. Compute lag_days from last finite observation to target_end_date. 4. If lag_days <= 28: prediction = last finite admissions (persistence). 5. If lag_days > 28: prior_date = target_end_date - 364 days. Filter df to rows with finite admissions ONLY (df_finite = df[finite_mask]). Compute date_diffs = (df_finite['date'] - prior_ts).abs(). Take idxmin to find closest. If date_distance <= 21: prediction = that value. Else: fallback to mean of last min(4,n) finite values, or 0. 6. Final safety: if not finite or negative, use median of all finite admissions or 0. Clamp to >= 0. Write to ./working/prediction.json. No Timedelta sentinel needed since we filter first.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "lag_days=14 <= 28, so short-lag persistence branch fires; prediction equals 142 (the last finite admissions on 2024-11-09)."
      }
    },
    {
      "title": "Smooth prior-year estimate with 2-week window mean",
      "hypothesis": "For the 7 long-lag origins, a single prior-year week's value is noisy (flu admissions vary week-to-week within the epidemic). Averaging all finite observations within ±14 days of the prior-year target date reduces variance and gives a more stable seasonal level. Expected effect: slightly lower MAE on the 7 long-lag origins (perhaps 10-30 points each) without affecting the 28 short-lag origins, yielding a small aggregate improvement over the single-point parent.",
      "rationale": "The long_lag fixed input shows calendar_rows 2023-11-11 (231) and 2023-11-25 (459) bracketing the prior-date 2023-11-18 (360). A single point is 360, but the 3-week mean is ~350, smoothing the spike. Across 7 long-lag origins this averaging should reduce outlier sensitivity.",
      "implementation_instructions": "1. Read inputs as in direction 1. 2. Short-lag (lag_days <= 28): prediction = last finite admissions (unchanged). 3. Long-lag (lag_days > 28): prior_date = target_end_date - 364 days. Filter to finite rows. Compute abs date difference from prior_date for each finite row. Select all rows where abs_diff <= 14 days. If count >= 1: prediction = mean of their admissions. If count == 0: fallback to mean of last min(4, n) finite admissions, or 0 if none. 4. Final safety: clamp to [0, inf), use median fallback if non-finite. Write to ./working/prediction.json. Deterministic, no randomness, well under 120s.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "lag_days=203 > 28, long-lag branch fires. prior_date=2023-11-18. Rows within ±14 days include 2023-11-18 (360) and neighbors like 2023-11-11 (231) and 2023-11-25 (459); prediction is their mean (~350), far above the persistence value of 151."
      }
    }
  ]
}