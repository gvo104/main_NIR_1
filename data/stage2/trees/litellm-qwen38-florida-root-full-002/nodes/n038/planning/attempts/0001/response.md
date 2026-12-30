{
  "directions": [
    {
      "title": "Short-lag seasonal-ratio persistence",
      "hypothesis": "When the last observation is within 28 days, multiply it by the prior-year week-over-week ratio for the same seasonal position. This should reduce flat-persistence bias during accelerating or decelerating flu weeks when 52-week anchors are available, and it changes n008's pure-persistence short-lag outputs.",
      "rationale": "The short_lag input gives last observation 2024-11-09=347 and prior-year anchors 2023-11-11=462 and 2023-11-25=701, showing a non-flat seasonal slope that the parent's pure persistence ignores.",
      "implementation_instructions": "Read task.json and history.csv. Parse dates; set issue = pd.Timestamp(task['issue_date']) and target = pd.Timestamp(task['target_end_date']); keep only rows with date <= issue, which should normally be all supplied rows. If empty, write 0.0. Compute last_date as the latest date and gap = (target - last_date).days. If gap <= 28: let v be the last admissions. Set target_prev = target - 364 days and last_prev = last_date - 364 days. In the released history, find the closest row to target_prev within 7 days and the closest row to last_prev within 7 days, breaking ties by earlier date. If both anchors exist and the last_prev value x is finite and > 0, set ratio = target_prev_value / x, clip ratio to [0.5, 2.0], and prediction = v * ratio. If either anchor is missing, x is zero or nonfinite, fall back to pure persistence v. Keep the parent's gap > 28 branch unchanged in this direction. Ensure the output is finite and nonnegative.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "Short-gap seasonal-ratio branch is active: anchors are 462 and 701, ratio 701/462 is within [0.5, 2.0], so prediction is 347 * 701 / 462 (about 526.5), not parent's 347."
      }
    },
    {
      "title": "Long-lag 52-week nearest analogue",
      "hypothesis": "When the last observation is more than 28 days before target, use the released observation closest to target_end_date - 364 days as the primary seasonal anchor. This preserves week-of-year/season phase and prioritizes the most recent prior season, improving long-lag forecasts when month/week-of-month rows are phase-misaligned or older seasons differ.",
      "rationale": "The long_lag input has last date 2024-04-27, gap 203 days, and calendar row 2023-11-18=652 exactly 364 days before target 2024-11-16; the parent first averages same month/week-of-month rows, discarding this precise 52-week alignment and repeating n008's long-branch logic.",
      "implementation_instructions": "Read task.json and history.csv as in the parent, and optionally filter to date <= issue_date. Keep the parent's gap <= 28 pure-persistence branch unchanged. If gap > 28: set annual_date = target_end_date - 364 days. Select history rows with dates within 14 days of annual_date and choose the row with minimum absolute date difference, breaking ties by earlier date. If found, prediction is that row's admissions. If no row is within 14 days, fall back to the parent's same month/week-of-month mean; if that is empty, use the overall mean of released history; if history is empty, write 0.0. Ensure the output is finite and nonnegative. This makes the long-gap estimate a date-matched 52-week analogue rather than a month/wom average.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "Long-gap 52-week analogue branch is active because gap is 203 days; the closest row to 2023-11-18 is 2023-11-18 with value 652, so the forecast is 652 rather than a month/wom average."
      }
    }
  ]
}