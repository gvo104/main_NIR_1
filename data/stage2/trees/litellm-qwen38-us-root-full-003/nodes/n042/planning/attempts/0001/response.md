{
  "directions": [
    {
      "title": "Long-lag latest prior-year same-week analog",
      "hypothesis": "When the latest observation lags target_end_date by more than 56 days, pure persistence uses a stale spring level. A latest prior-year same-Saturday-week analog supplies the relevant fall/winter seasonal magnitude and should reduce MAE on the 7 long-lag origins while leaving the 28 short-lag origins as persistence. This also avoids repeating n000's predictions on long-lag origins.",
      "rationale": "The supplied long_lag case has last observation 2024-04-27=2337, target 2024-11-16 with gap 203, and calendar row 2023-11-18=3422. The parent discards this same-week seasonal row. Ancestor n003 shows seasonal estimates are not a universal replacement, but a targeted long-lag branch can use them where the current level is far from the target date.",
      "implementation_instructions": "Read task.json and history.csv; parse and sort date; keep date <= issue_date and date < target_end_date. If empty, write 0. Let y_last be admissions of the last row and gap = (target_end_date - last_date).days. If gap >= 56: for k=1,2,3,4,5 compute anchor = target_end_date - 364*k days; find the first kept row with date == anchor. If found, forecast = that row's admissions and stop. If no anchor is found, fallback forecast = y_last. If gap < 56, forecast = y_last. Replace nonfinite with 0, clip to >=0, write prediction.json. No learned model; deterministic O(rows).",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "gap=203 triggers the seasonal branch; anchor 2024-11-16-364=2023-11-18 is present with admissions 3422, so prediction is 3422, not persistence 2337."
      }
    },
    {
      "title": "Short-lag positive trend with prior-year cap",
      "hypothesis": "For gap <= 21 origins, persistence ignores recent acceleration. Extrapolating the last positive day-to-day change to the actual target gap, while capping at the prior-year same week when it is above the current level, should reduce underprediction on rising short-lag seasons without replacing persistence on flat or declining weeks.",
      "rationale": "Ancestors show broad recent averages were worse than persistence, so this keeps persistence as the floor. short_lag recent rows show 2024-10-26=1070, 2024-11-02=1440, 2024-11-09=2516, and calendar row 2023-11-25=4387 is a same-week prior-year value. The parent would output only 2516, discarding the positive trend and seasonal magnitude available at issue time.",
      "implementation_instructions": "Read/filter history as in the parent: keep date <= issue_date and date < target_end_date; if empty write 0. Let last_date/y_last be the last row and prev_date/y_prev the previous row; gap=(target_end_date-last_date).days. If gap <= 21, len>=2, y_last>0, y_prev>0, and y_last>y_prev: days_between=(last_date-prev_date).days; if days_between>0, trend=y_last + ((y_last-y_prev)/days_between)*gap, else trend=y_last. Find seasonal row with date == target_end_date - 364 days. If seasonal exists and seasonal >= y_last, forecast=min(trend, seasonal); else forecast=trend if trend>y_last else y_last. If trend is nonfinite, use y_last. All other cases use y_last. Clip nonnegative, replace nonfinite with 0, write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2023-11-25"
        ],
        "expected": "gap=14 and 2516>1440 trigger trend branch; trend=2516+(2516-1440)/7*14=4668, prior-year 2023-11-25=4387 caps it, so prediction is 4387."
      }
    }
  ]
}