{
  "directions": [
    {
      "title": "Short-gap median seasonal ratio",
      "hypothesis": "On 14-day origins, the median of the last up-to-four matched 52-week ratios estimates current-season intensity more stably than the parent's single latest ratio, reducing error from anomalous reporting weeks while preserving the parent's seasonal-scale mechanism when only one comparable pair exists.",
      "rationale": "Parent's 361.9 MAE supports the 52-week scale, but short_lag contains several recent current-season rows ending at 2024-11-09=182 with a published matched analogue 2023-11-11=427, while the parent scales target analogue 2023-11-25=534 using only the latest valid ratio.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, keep dates <= issue_date. If history is empty, write prediction 0 and stop. Let latest_date=max(date) and gap=(target_end_date-latest_date).days. Compute A at target_end_date-364 by exact match then nearest within 7 days; if none, A=mean of last min(4,len) admissions. If gap <=56, take the last up-to-4 rows. For each row r, find prior value at r.date-364 by exact match then within 7 days; keep pairs with prior value >0 and compute ratio=current/prior. If 3 or more ratios exist, ratio_est=median; if 2, mean; if 1, that ratio; if none, ratio_est=None. If gap >56, use the parent fallback: scan rows from latest to oldest and use the first positive prior ratio. If ratio_est is not None, prediction=ratio_est*A, else prediction=A. Ignore zero or missing prior denominators. Clamp nonfinite or negative prediction to 0. Write the JSON object with key prediction to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap=14 days takes the short-gap branch; 2024-11-09/2023-11-11 is a valid positive ratio and 2023-11-25=534 is the seasonal anchor, so the method writes a finite nonnegative ratio-branch forecast."
      }
    },
    {
      "title": "Long-gap seasonal anchor guard",
      "hypothesis": "When the latest released observation is far from target, an out-of-season spring ratio is a weak predictor of next winter; using only the 52-week seasonal anchor for gap >112 days leaves 14-day origins unchanged and should reduce long-lag MAE.",
      "rationale": "Parent's 361.9 MAE includes seven long-gap origins; long_lag has target_lag_days 203, latest row 2024-04-27=150, target anchor 2023-11-18=373, and the parent's first valid ratio would use the distant spring pair 2024-04-27/2023-04-29=150/110.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, keep dates <= issue_date. If history is empty, write prediction 0 and stop. Let latest_date=max(date) and gap=(target_end_date-latest_date).days. Compute A at target_end_date-364 by exact match then nearest within 7 days; if none, A=mean of last min(4,len) admissions. If gap >112, set prediction=A and do not compute a current-season ratio. If gap <=112, use the parent ratio rule: scan rows from latest to oldest, find the first row whose prior value at date-364 (exact or within 7 days) is positive, set ratio=current/prior, and prediction=ratio*A; if no valid ratio, prediction=A. Ignore zero or missing prior denominators. Clamp nonfinite or negative prediction to 0. Write the JSON object with key prediction to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "gap=203 days triggers the long-gap branch; forecast uses 2023-11-18=373 as the seasonal anchor and does not multiply by 2024-04-27/2023-04-29, so prediction is 373.0."
      }
    }
  ]
}