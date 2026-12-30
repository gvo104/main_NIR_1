{
  "directions": [
    {
      "title": "Short-lag trend-anchored seasonal blend",
      "hypothesis": "For the 28 fourteen-day origins, the target week is close enough that recent weekly momentum carries information not in the parent's single last-value-to-prior-year ratio. Blending a damped two-step trend from the last four weeks with the parent 52-week seasonal ratio should lower MAE in ramping weeks, and the method should degrade to the parent seasonal forecast when the seasonal prerequisite is missing.",
      "rationale": "Fixed short_lag recent rows show admissions rising from 2024-10-19=5 to 2024-11-09=34, while the parent only uses last_val=34 relative to 2023-11-11=54 and target prior 2023-11-25=102, discarding the visible four-week ramp.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep rows with date <= issue_date and sort; if empty write 0.0. Compute last_date, last_val, and gap=(target_end_date-last_date).days. Reuse the parent get_value helper with 3-day tolerance. If gap <=21, compute seasonal exactly as parent: target_prior=get_value(target_end_date-364 days), last_prior=get_value(last_date-364 days); if both are finite and >0, ratio=clip(last_val/last_prior,0.25,4.0) and seasonal=target_prior*ratio, otherwise seasonal=last_val. Compute trend: take the last up to 4 finite rows; if at least 3 exist, set slope=(last_val-val_at_start)/((last_date-start_date).days/7.0) when the date span is >0 days, otherwise set slope=0; trend=last_val+0.7*slope*(gap/7.0). If fewer than 3 rows, the date span is zero, trend is nonfinite, or trend<0, set trend=last_val. If seasonal is finite and trend is finite, prediction=0.6*seasonal+0.4*trend; otherwise prediction=seasonal. If prediction is nonfinite, fallback to last_val; if last_val nonfinite, use 0.0. Clamp to max(0.0, float(prediction)). For gap>21, leave the parent large-gap branch unchanged. Uses only supplied files and fixed constants.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-02",
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "gap is 14 days, so the program takes the short-lag branch; with target prior 2023-11-25=102, last 2024-11-09=34, and positive recent trend from 2024-11-02=27 to 2024-11-09=34, it writes a finite nonnegative forecast greater than 34 and not equal to the raw last value."
      }
    },
    {
      "title": "Long-gap most-recent seasonal baseline",
      "hypothesis": "For the 7 origins with 161-203 day gaps, the most recent available prior-year value at the target week is a cleaner seasonal baseline than an unweighted average of up to three prior years. Using k=1 when available, with k=2 or k=3 only as fallbacks, should reduce large-gap MAE by avoiding older atypical seasons and should match the direct seasonal anchor in the fixed long_lag case.",
      "rationale": "Parent n045 has MAE 279.150, worse than ancestor n021 268.193, while its short-lag code is the same seasonal ratio; this makes the changed large-gap aggregation a plausible target for improvement. The fixed long_lag case supplies a direct target-prior observation 2023-11-18=72.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep rows with date <= issue_date and sort; if empty write 0.0. Compute last_date, last_val, and gap=(target_end_date-last_date).days. Reuse the parent get_value helper with 3-day tolerance. If gap <=21, use the parent short-lag branch unchanged. If gap >21, scan k=1,2,3; date_k=target_end_date-364*k days; val_k=get_value(date_k); the first finite val_k is prediction. If no val_k is found, prediction=last_val. If last_val is nonfinite, prediction=0.0. Clamp to max(0.0, float(prediction)). No division is used, so there is no zero-denominator case; a found zero admissions value is a valid forecast. This changes only the large-gap aggregation from an unweighted mean to the most recent available target-prior observation.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "gap is 203 days, so it takes the large-gap branch; because target_end_date-364 days resolves to 2023-11-18=72, the first found target-prior value is 72 and the program writes exactly 72, not the last spring value 86 from 2024-04-27."
      }
    }
  ]
}