{
  "directions": [
    {
      "title": "Calendar-aligned weighted seasonal regression",
      "hypothesis": "The 14-day short-lag origins require the linear trend term to be evaluated two weekly steps after the last row, not one. Aligning t_target to target_end_date should remove a systematic one-week trend bias and lower MAE on the 28 short-lag origins, especially when recent admissions are rising or falling.",
      "rationale": "The parent code sets t_target=float(n), but the short_lag fixed input has target_lag_days=14 with last date 2024-11-09 and target 2024-11-23, and the validation origins show 28 cases at a 14-day lag. This discards the actual calendar horizon from the latest released observation.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date. If history is empty, write 0.0. Compute last_date, last_admissions, and gap_days from target_end_date. For gap_days <= 28 and n >= 10, keep the parent feature matrix [1, sin(2*pi*iso_week/52), cos(2*pi*iso_week/52), t] with t=0..n-1 and exponential weights lambda=ln(2)/26. Set h_weeks=max(1.0, gap_days/7.0) and t_target=(n-1)+h_weeks instead of n. Solve weighted least squares by applying sqrt(weights) to X and y and using np.linalg.lstsq. If n<10, exception, or nonfinite result, fall back to last_admissions. For gap_days > 28, keep the parent annual analogue: nearest history date to target_end_date - 364 days within 14 days; otherwise median of last 4 observations; otherwise last observation. Clip to nonnegative and replace nonfinite values with last_admissions (or 0.0 if no history). Write ./working/prediction.json deterministically.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "Short-lag branch: with history_rows=111, last date 2024-11-09, target 2024-11-23, h_weeks=2.0 and target_t=(111-1)+2=112.0; prediction is finite and nonnegative."
      }
    },
    {
      "title": "Calendar-horizon median momentum",
      "hypothesis": "Weekly influenza admissions contain short-term momentum that global WLS can blur. A clipped median of the last up to three week-to-week changes, scaled by the calendar horizon, should improve the 28 14-day origins when the most recent weeks show net directional movement, as in the short_lag rise from 30 to 142.",
      "rationale": "Ancestor n006, trend-adjusted last observation, achieved MAE 465.7, far below the parent's 922.5, indicating recent local level/trend is a stronger aggregate signal than the global seasonal regression for this task.",
      "implementation_instructions": "Read inputs and sort by date; if empty, write 0.0. Compute gap_days to target_end_date. For gap_days <= 28: if n >= 2, compute at most the last three week-to-week differences y[i]-y[i-1] for i=n-3 through n-1 (or all available if n<4). Let d=median(differences), or 0 if no differences or d is nonfinite. Let h_weeks=max(1.0, gap_days/7.0). Set forecast=last_admissions + 0.5*d*h_weeks. Cap to [0, last_admissions + 3*max(0.0,d)]; if nonfinite, use last_admissions. If n<2, forecast=last_admissions. For gap_days > 28, use the parent annual analogue: nearest history date to target_end_date - 364 days within 14 days; otherwise median of last 4 observations; otherwise last observation. Write one finite nonnegative JSON value to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-26",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "Short-lag momentum branch: h_weeks=2; last three supplied weekly changes are 60, -41, 53, median d=53; prediction = 142 + 0.5*53*2 = 195.0 after clipping."
      }
    }
  ]
}