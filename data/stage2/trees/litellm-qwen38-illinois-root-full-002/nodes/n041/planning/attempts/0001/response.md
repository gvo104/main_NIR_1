{
  "directions": [
    {
      "title": "Fix ordinal via Timestamp.apply",
      "hypothesis": "The parent's logic (persistence for short-lag, windowed annual analogue for long-lag) is sound; the only failure is the pandas API call. Using df[\"date\"].apply(lambda x: x.toordinal()) on Timestamp objects will produce the same integer ordinals and restore the intended forecast. Expected MAE should match n008's 265.1 or better since the windowed analogue reduces variance on long-lag origins.",
      "rationale": "The error message shows AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'. pandas Timestamp objects do have .toordinal(), but the .dt accessor does not expose it. The fix is a one-line change that preserves all downstream arithmetic.",
      "implementation_instructions": "1. Load task.json to get target_end_date; compute target_ord = pd.to_datetime(task['target_end_date']).toordinal(). 2. Load history.csv, parse dates with pd.to_datetime, sort by date. 3. Compute day_ord = df['date'].apply(lambda x: x.toordinal()).values.astype(np.int64). 4. If series empty, prediction=0. 5. Compute lag_days = target_ord - int(day_ord[-1]). 6. If lag_days <= 30: prediction = float(series[-1]) (persistence). 7. Else: analogue_ord = target_ord - 365; diff = np.abs(day_ord - analogue_ord); window_mask = diff <= 14; if window_mask.sum() >= 1: prediction = float(series[window_mask].mean()); else: prediction = float(series[np.argmin(diff)]). 8. Clamp to max(0.0, prediction); if not finite, set 0. 9. Write {\"prediction\": prediction} to ./working/prediction.json. Fallback for empty history: prediction=0. No external packages beyond numpy, pandas, json, os needed.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "lag_days = 14 <= 30, so the short-lag branch fires and prediction equals the last observation value 34 (from 2024-11-09)."
      }
    },
    {
      "title": "Fix ordinal via numpy datetime64 int64",
      "hypothesis": "Converting the date column to numpy datetime64[ns] and extracting the underlying int64 nanosecond values avoids all pandas .dt accessor pitfalls. All window arithmetic (target_ord - 365, ±14-day window) is then done in integer nanosecond space. The forecast logic and output are identical to the parent's intent, but the date conversion is bulletproof across pandas versions.",
      "rationale": "The parent's stated motivation for using integer ordinals was to avoid TimedeltaIndex API risks. Using np.int64 nanoseconds achieves the same goal with a simpler conversion path (df['date'].values.astype('int64')) that is guaranteed to work on any pandas version that supports to_datetime.",
      "implementation_instructions": "1. Load task.json; target_ns = pd.Timestamp(task['target_end_date']).value (int64 nanoseconds since epoch). 2. Load history.csv, parse dates, sort. 3. date_ns = df['date'].values.astype('int64') (nanoseconds since epoch). 4. If series empty, prediction=0. 5. lag_ns = target_ns - int(date_ns[-1]); lag_days = lag_ns // (86400 * 10**9). 6. If lag_days <= 30: prediction = float(series[-1]). 7. Else: ONE_YEAR_NS = 365 * 86400 * 10**9; analogue_ns = target_ns - ONE_YEAR_NS; WINDOW_NS = 14 * 86400 * 10**9; diff = np.abs(date_ns - analogue_ns); window_mask = diff <= WINDOW_NS; if window_mask.sum() >= 1: prediction = float(series[window_mask].mean()); else: prediction = float(series[np.argmin(diff)]). 8. Clamp nonnegative, finite. 9. Write prediction.json. Fallback: empty history gives 0; no-observations-in-window falls back to nearest single point. Deterministic, no randomness, well under 120s.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-20"],
        "expected": "lag_days = 203 > 30, so the long-lag branch fires. analogue = 2024-11-16 minus 365 days = 2023-11-17. Observation 2023-11-18 (value 72) is within the ±14-day window, so it is included in the mean. Prediction equals the mean of all history rows within ±14 days of 2023-11-17."
      }
    }
  ]
}