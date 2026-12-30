{
  "directions": [
    {
      "title": "Lag-stratified log1p seasonal Ridge with long-gap prior fallback",
      "hypothesis": "The parent's pooled Ridge combines all 14-day and 161-203-day origins in one raw linear model, which is consistent with its worse aggregate MAE (466 vs 275). Stratifying by lag, standardising, modelling log1p counts, and requiring enough same-gap examples should make rare long-gap origins use the previous-year target instead of contaminated short-lag coefficients, reducing overall MAE.",
      "rationale": "In the supplied long_lag case, history_rows=83, target_lag_days=203, x_last=86 on 2024-04-27, x_t364=72 on 2023-11-18, and x_last364=19 on 2023-04-29; the parent code fits all L_values together whenever total examples reach 20.",
      "implementation_instructions": "Preserve the parent's single-output gap-aware seasonal method. Parse task.json and history.csv; keep rows date <= issue_date and sort. If empty write 0. Let last_date be the last retained date and gap=(target_end_date-last_date).days. Use the released lag set [14,161,168,175,182,189,196,203]; choose current L as gap if present, else the nearest lag within 3 days, else fallback. For each historical target d and each known L, create a training row only if d-L and d-364 are present (nearest within 3 days is acceptable for weekly Saturdays). Set y=log1p(value(d)); features are value(d-L), value(d-364), and value(d-L-364) with missing previous-year last value set to 0. All feature dates are <= d-L, matching information available at simulated origin d with lag L. Group rows by L. At test, compute x_last=value(last_date), x_t364=value(target_end_date-364), x_last364=value(last_date-364 or 0). If current L group has at least 50 rows and x_t364 is available, standardise each feature using training mean/std (std=0 -> scale 0), fit sklearn Ridge alpha=1.0 on log1p targets, predict, take expm1, and clamp to >=0. Otherwise fallback to x_t364 if finite and >=0, else x_last if finite and >=0, else 0. Ensure output finite nonnegative.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2023-04-29",
          "2024-04-27"
        ],
        "expected": "gap=203 selects L=203; with 83 rows the same-gap training count is below 50, so the program takes the seasonal fallback and writes 72 from 2023-11-18."
      }
    },
    {
      "title": "Short-lag 52-week seasonal ratio",
      "hypothesis": "For the 28 fourteen-day origins, the next week is close enough that current admissions relative to the same week 364 days ago should scale the previous-year target. This multiplicative seasonal adjustment should beat both pure last observation and pure previous-year when the current season is materially stronger or weaker than the previous season.",
      "rationale": "The supplied short_lag case has recent 2024-11-09=34, prior-year same week 2023-11-11=54, and previous-year target 2023-11-25=102, giving a 52-week ratio of 34/54 and recent growth 2,1,5,12,27,34.",
      "implementation_instructions": "Implement a standalone seasonal-ratio forecaster. Read task.json/history.csv; keep rows date <= issue_date and sort. If empty write 0. Let last_date and last_val be the last retained row, gap=(target_end_date-last_date).days. Get value(t) by exact date or nearest within 3 days. Compute target_prior=value(target_end_date-364) and last_prior=value(last_date-364). If gap <=21: if last_prior is available and >0 and target_prior is available and >0, ratio=last_val/last_prior clipped to [0.25,4], pred=target_prior*ratio; else pred=last_val. If gap >21: pred=target_prior if available and >=0, else last_val. Clamp pred to finite nonnegative; if nonfinite use last_val if finite else 0. Use 364-day offsets to preserve the weekly Saturday calendar.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap=14 enters the short branch; last_val=34, last_prior=54, target_prior=102, so prediction is 102*34/54 approx 64.22, finite nonnegative."
      }
    }
  ]
}