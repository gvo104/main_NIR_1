{
  "directions": [
    {
      "title": "Stale prior-year anchor",
      "hypothesis": "For 161-203 day lags, the parent assumes this spring's peak intensity relative to last spring predicts November level. That assumption is weaker than same-calendar recurrence when no current-season weeks near the target exist; dropping the peak multiplier should reduce stale-origin MAE and overall MAE.",
      "rationale": "Ancestor MAE rose from 423.72 at n017 to 471.26 at n037, and the added stale operation was peak-ratio scaling; seven validation origins have 161-203 day lags.",
      "implementation_instructions": "Keep the parent interface. Read task.json and history.csv; filter to date <= issue_date, sort by date, and compute last_obs_date and days_to_target = target_end_date - last_obs_date. If days_to_target > 84, replace the parent's stale branch: set target_prior_date = target_end_date - 364 days, find the nearest history date within 7 days (ties use the later date), and forecast that admissions value. Do not compute current_peak, prior_peak, or intensity_ratio. Fallbacks: if history is empty write 0; if no date matches within 7 days, write last_observed_value; if last_observed_value is missing or nonfinite, write 0; finally clamp to finite nonnegative. For days_to_target <= 84, keep the parent fresh branch unchanged. Deterministic and linear time.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "days_to_target = 203, so stale branch is used; nearest prior-year target is 2023-11-18 with 123, so prediction is 123."
      }
    },
    {
      "title": "Fresh latest-pair seasonal ratio",
      "hypothesis": "For 14-day fresh origins, a recent seasonal ramp is better captured by the most recent current/prior-year pair than by a 4-week median ratio; this should reduce fresh-origin MAE when the latest week jumps relative to older weeks.",
      "rationale": "n007 had MAE 374.52 before n017's 4-week median ratio raised MAE to 423.72, and short_lag recent rows rise from 15 on 2024-11-02 to 55 on 2024-11-09 while prior-year 2023-11-11 is 88.",
      "implementation_instructions": "Modify only the parent fresh branch (days_to_target <= 84). Filter history to date <= issue_date and sort. Find target_prior as the nearest history value within 7 days of target_end_date - 364 days; if missing, use last_observed_value. For the ratio, scan from most recent to oldest and select the first row d whose counterpart d - 364 days is within 7 days of an observed history date and whose prior-year value is at least 5; ignore zero prior-year denominators. Compute ratio = d_value / prior_value, clip to [0.1, 10], and forecast ratio * target_prior. If no such row exists, use the median of all valid ratios with prior_value >= 5; if none, use last_observed_value. Keep the parent stale branch unchanged. Clamp output to finite nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "fresh branch uses latest valid pair 2024-11-09=55 and 2023-11-11=88; target_prior is 2023-11-25=178; prediction is 178*55/88=111.25."
      }
    }
  ]
}