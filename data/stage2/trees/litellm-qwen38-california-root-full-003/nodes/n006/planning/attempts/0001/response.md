{
  "directions": [
    {
      "title": "Short-lag latest-pair 364-day ratio",
      "hypothesis": "Because the parent's aggregate MAE (779.63) is worse than the persistence ancestor (525.77), the six-pair ratio average may be overfitting seasonal scale. At the 28 one-week-ahead origins, the newest valid 364-day pair should give a less biased current-season scale, reducing MAE when early-season prior-year denominators are small or from a different epidemic phase.",
      "rationale": "The short_lag fixed case shows last row 2024-11-09=142, prior-year same-week 2023-11-11=231, and target last-year 2023-11-25=459, so the newest pair is directly available while the parent also mixes in 2024-10-05=30 and 2024-10-12=30.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and convert admissions to float. If no finite rows write 0. If fewer than 3 finite rows write mean finite. Let last_date be the final finite date and gap=(target_end_date-last_date).days. If gap<=21: target_ly=target_end_date-364 days. Base is the finite row nearest target_ly, accepted only if abs difference<=21 days and value>0. If base accepted, scan the last up to 3 finite rows from newest to oldest; for each, prior_target=date-364 days and prior is the finite row nearest prior_target; if abs difference<=21 days and prior value>0, set ratio=value/prior and stop. pred=base*ratio if ratio found, else base. If no base accepted, pred=last finite value. If gap>21: pred=last finite value. Fallbacks: zero prior denominators are skipped; missing base uses last finite; nonfinite pred uses last finite else 0; clip to >=0 and write finite.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap=14 selects short branch; base 2023-11-25=459 and newest ratio 142/231, so prediction is approx 282.16."
      }
    },
    {
      "title": "Long-lag seasonal naive anchor",
      "hypothesis": "Seven origins have the latest observation 161-203 days before target. In those cases the last six rows are off-season, so 364-day ratios estimate spring-to-spring change, not the target autumn level. Using the nearest prior-year same-week observation when the gap exceeds 21 days should reduce MAE on those long-lag origins by preserving seasonal timing without off-season scaling.",
      "rationale": "The long_lag fixed case has last row 2024-04-27=151, target 2024-11-16, and an available prior-year target-week observation 2023-11-18=360, while the parent's prior-year lookup for 2024-04-27 would use 2023-04-29=26.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and convert admissions to float. If no finite rows write 0. If fewer than 3 finite rows write mean finite. Let last_date be the final finite date and gap=(target_end_date-last_date).days. If gap>21: target_ly=target_end_date-364 days. Candidate is the finite row nearest target_ly; if abs difference<=21 days, pred=candidate value. If no candidate within 21 days, use the mean of finite rows within 21 days of target_ly-364 days if any exist, otherwise last finite value. If gap<=21: pred=last finite value. Fallbacks: nonfinite candidate falls through to the next fallback; no ratio is computed so zero denominators are not relevant; nonfinite pred uses last finite else 0; clip to >=0 and write finite.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap=203 selects long branch; nearest target_ly 2023-11-18 gives prediction 360 and the 2024-04-27=151 / 2023-04-29=26 ratio is not used."
      }
    }
  ]
}