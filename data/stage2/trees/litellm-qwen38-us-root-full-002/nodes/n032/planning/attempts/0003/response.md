{
  "directions": [
    {
      "title": "Short-lag average of YoY scale and six-week OLS trend",
      "hypothesis": "For lag<=28 origins, the prior-year ratio captures seasonal acceleration but can be displaced from the current trajectory; averaging it with the six-week OLS trend bounds the forecast to recently observed levels, expected to reduce MAE on the 28 short-lag validation origins when the seasonal ratio and recent trend disagree.",
      "rationale": "short_lag recent_rows rise from 287 on 2024-10-05 to 2516 on 2024-11-09, while calendar_rows 2023-11-11=2776 and 2023-11-25=4387 make the parent YoY scale high; the parent discards its OLS estimate except as fallback.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If empty, write 0. Compute last_date, last_adm, lag=(target_end_date-last_date).days. If lag<=28: compute S with parent short-lag logic: target_analogue=target_end_date-364 days, last_analogue=last_date-364 days, lookup exact or nearest within 14 days; if either value is missing/nonfinite or last_val<=0, set S=OLS. Otherwise S=last_adm*target_val/last_val, clipped to >=0 and replaced by OLS if nonfinite. Compute T as OLS on the last up-to-6 rows with x=days from the first of those rows and target_x=days to target_end_date; if fewer than 3 rows use persistence; clip >=0 and replace nonfinite with persistence. Final=(S+T)/2 if both finite, otherwise the finite one, otherwise last_adm. If lag>28, keep parent long-lag seasonal window median unchanged. Ensure prediction is finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "short-lag branch executes; analogue windows for 2023-11-23 and 2023-11-09 contain 2023-11-25 (4387) and 2023-11-11 (2776); T uses last six rows ending 2024-11-09 (2516); output finite nonnegative and, when both S and T finite, between S and T."
      }
    },
    {
      "title": "Long-lag multi-year 52-week analogue median",
      "hypothesis": "For lag>28 origins, a one-year local median can be distorted by an atypical season; taking the median of same-date analogues from all available previous years (target minus 364 days times k, within 7 days then 14 days) gives a more stable seasonal level, expected to reduce long-lag MAE when multiple years exist in history.",
      "rationale": "long_lag has target 2024-11-16, last observation 2024-04-27 (203-day lag), and calendar_rows include 2023-11-18=3422; the parent uses only the 2023 plus/minus 21-day window and discards possible 2022 same-season analogues.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If empty, write 0. Compute last_date, lag=(target_end_date-last_date).days. If lag<=28, keep parent short-lag YoY scaling unchanged. If lag>28: initialize candidates=[]; for k=1,2,3 while analogue=target_end_date-364 days*k is at least df.date.min(): take rows with abs(date-analogue)<=7 days; if none, use <=14 days; if any finite rows remain, append their admissions median. If candidates is nonempty, prediction=median(candidates). Otherwise fall back to parent long-lag logic: median of rows within 21 days of target-364 days, then 35 days, then prev-year same-month plus/minus one month, then last-52 median, then 0. Ensure prediction finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "long-lag multi-year branch executes; 2023-11-18 (3422) is within 7 days of 2023-11-16 and is included in an annual median; 2024-04-27 (2337) is not in that November analogue window; output finite nonnegative and not the last-52 fallback."
      }
    }
  ]
}