{
  "directions": [
    {
      "title": "Short-lag last-week forecast adjusted by one-year-ago target/current ratio",
      "hypothesis": "At 14-day gaps the parent's last observation captures the current level but discards within-season progression. The one-year-ago target/current admission ratio indicates whether the target week is historically higher or lower than the current week. A capped blend of the last week with this ratio should reduce MAE on short-lag origins during seasonal rise or decline, and it changes the repeated parent output when the ratio is not near 1.",
      "rationale": "The short_lag case shows last week 2024-11-09=142, one-year-ago target 2023-11-25=459, and one-year-ago current 2023-11-11=231, so the historical target/current ratio is about 1.99 while the parent predicts only 142.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date; coerce admissions to numeric; keep rows with date <= issue_date and finite admissions. If no rows, write 0. Let last_date and last_val be the final row and gap=(target_end_date-last_date).days. If gap <= 28: choose target_ref as the finite row closest to target_end_date-364 days within 21 days, and cur_ref closest to last_date-364 days within 21 days; ties choose the earlier date. If target_ref is missing or nonpositive, set forecast=last_val. If cur_ref is missing or <=0, set ratio=1. Otherwise ratio=clip(target_ref/cur_ref, 0.5, 2.5). Set seasonal=last_val*ratio if last_val>0 else (target_ref if target_ref is finite and positive else 0). forecast=0.75*last_val+0.25*seasonal. If gap > 28: use the parent long-lag rule, mean of rows within 14 days of target_end_date-364 days; if none, median of last 4 rows; if none, last_val. Clip forecast to >=0, ensure finite, and write it.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "short_lag enters gap<=28; using supplied exact refs 2023-11-25=459 and 2023-11-11=231 with last=142, ratio=459/231 is inside the cap; prediction=142*(0.75+0.25*459/231) ~= 177.04, finite and >142."
      }
    },
    {
      "title": "Long-lag prior-year target anchor with capped current-year scale",
      "hypothesis": "For 161-203-day gaps, the prior-year target date carries the seasonal magnitude, but the parent ignores the current-year scale. A capped ratio of the current last observation to the one-year-ago current date can shift the seasonal anchor when the current year is moderately above or below the prior year at a comparable recent date. The cap prevents overreaction over a multi-month horizon and avoids repeating the parent's unchanged long-lag output.",
      "rationale": "The long_lag case has prior-year target 2023-11-18=360, current last 2024-04-27=151, and prior-year current 2023-04-29=26, so the current-year scale is far above the prior-year spring and can justify a bounded upward adjustment to the 360 anchor.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date; coerce admissions to numeric; keep rows with date <= issue_date and finite admissions. If no rows, write 0. Let last_date and last_val be the final row and gap=(target_end_date-last_date).days. If gap <= 28, use last_val as in the parent. If gap > 28: choose target_anchor as the finite row closest to target_end_date-364 days within 21 days; if none, mean rows within 28 days; if none, median of last 4 rows; if none, last_val. Choose current_anchor as the finite row closest to last_date-364 days within 21 days; ties choose the earlier date. If current_anchor is missing or <=0, set scale=1. Otherwise scale=clip(last_val/current_anchor, 0.75, 1.25). forecast=target_anchor*scale. Clip forecast to >=0, ensure finite, and write it.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "long_lag enters gap>28; using supplied target anchor 2023-11-18=360, current anchor 2023-04-29=26, and last 2024-04-27=151, scale=151/26 is capped at 1.25; prediction=360*1.25=450.0."
      }
    }
  ]
}