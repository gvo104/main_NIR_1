{
  "directions": [
    {
      "title": "Short-lag YoY seasonal scaling",
      "hypothesis": "For lag<=28 origins, OLS trend uses only the recent 2024 trajectory and discards prior-year seasonal growth. Scaling the last observed week by the previous-year week-over-week change from the last week's 52-week analogue to the target's 52-week analogue should improve short-lag MAE when both previous-year dates are available, and it produces origin-specific predictions rather than repeated trend values.",
      "rationale": "short_lag provides last observation 2024-11-09=2516, previous-year same-week 2023-11-11=2776, and target analogue 2023-11-25=4387, so a usable YoY seasonal growth factor exists.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. Compute last_date, last_adm, and lag=(target_end_date-last_date).days. If lag<=28: compute target_analogue=target_end_date-364d and last_analogue=last_date-364d. For each analogue, if multiple rows share the exact date use their median; if no exact row, use the nearest row within 14 calendar days, with ties broken by earliest date. If either value is missing, nonfinite, or last_val<=0, fall back to the parent short-lag OLS trend on the last up-to-6 rows, or persistence if fewer than 3 rows. Otherwise prediction=last_adm*target_val/last_val. Clip to 0 and replace any nonfinite result with the OLS/persistence fallback. If lag>28, keep the parent long-lag seasonal window median unchanged. Use only history.csv rows; all operations are deterministic and linear in history length.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Uses the short-lag YoY branch because 2024-11-09 to 2024-11-23 is 14 days; exact analogues exist, so prediction is 2516*4387/2776, approximately 3976.1, finite nonnegative."
      }
    },
    {
      "title": "Long-lag local prior-year linear season",
      "hypothesis": "For lag>28 origins, the parent's broad seasonal median can yield repeated long-lag forecasts for nearby target dates and ignores the previous-year trend around the analogue. Fitting a local OLS trend to previous-year rows within 21 days of target_end_date-364d and evaluating at the exact analogue gives date-specific seasonal predictions, reducing repeated predictions and using the local prior-year seasonal shape at the long lead time.",
      "rationale": "long_lag has no current-season data near target: last row 2024-04-27=2337, target 2024-11-16, while the exact 52-week analogue 2023-11-18=3422 is available in history.",
      "implementation_instructions": "Read inputs and sort. Compute lag. If lag>28: analogue=target_end_date-364d. Select rows with abs(date-analogue)<=21d. If count>=2 and date variance>0, fit OLS admissions~day_offset from analogue; these previous-year dates are the training features matching the target calendar season because current-season rows are absent at this long lead time, and prediction=intercept. If count==1, prediction=that row's admissions. If date variance is zero, use the median of the selected rows. If count==0, fall back to the parent long-lag chain: median within 35d, previous-year same month plus or minus one month median, median of last 52 rows, then 0 for empty history. If the local OLS prediction is nonfinite or negative, use the median of the selected local rows if available, otherwise use the same fallback. If lag<=28, keep the parent OLS recent trend unchanged. Deterministic and uses only history.csv rows.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "Enters the long-lag local prior-year branch because 2024-04-27 to 2024-11-16 is 203 days; the local previous-year window contains 2023-11-18=3422, so the output is finite nonnegative and derived from that November 2023 window, not the short-lag branch."
      }
    }
  ]
}