{
  "directions": [
    {
      "title": "Damped OLS trend for short-lag persistence",
      "hypothesis": "When gap_days <= 28, the parent's last-value persistence assumes the admissions level is flat over the horizon and discards recent slope. A damped OLS trend on the last up to six weekly observations should reduce short-lag MAE when the last several weeks are consistently rising or falling, because it moves the point estimate in the observed direction while the 0.5 shrinkage limits overshoot. This also makes short-lag predictions depend on each origin's recent path rather than repeating a static estimate.",
      "rationale": "The validation set has 28 short-lag origins, and the supplied short_lag recent rows include 2024-10-05=30, 2024-10-19=70, and 2024-11-09=142, showing recent upward movement that the parent's persistence value 142 does not use.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If issue_date is present, keep rows with date <= issue_date. If no rows remain, write 0. Let last_date and last_val be the final row, gap_days=(target_end_date-last_date).days, and horizon_weeks=max(0.0, gap_days/7.0). If gap_days <= 28: take the last m=min(6, len(df)) rows. Compute x=(date-last_date).days/7.0 and y=admissions. If m>=2, compute x_mean and y_mean; var_x=sum((x-x_mean)^2). If var_x>0 and finite, slope=sum((x-x_mean)*(y-y_mean))/var_x, otherwise slope=0. If slope is finite, prediction=last_val + 0.5*slope*horizon_weeks, otherwise prediction=last_val. If gap_days > 28: use the parent fallback: cand=target_end_date-364 days; prediction=mean of admissions within +/-14 days of cand, else mean within +/-28 days, else median of all admissions, else 0. Clamp to 0 and require finite. Write ./working/prediction.json with the prediction number. Deterministic and O(rows).",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-10-05",
          "2024-10-19",
          "2024-11-09"
        ],
        "expected": "gap_days=14 selects the damped-trend branch; the six supplied recent rows have a positive OLS slope, so the forecast for 2024-11-23 is greater than the last observed value 142."
      }
    },
    {
      "title": "Annual ISO-week median for stale long-lag forecasts",
      "hypothesis": "When gap_days > 28, the parent uses only a +/-14-day window around target_end-364, assuming the immediately prior year is the best seasonal analogue and discarding the multi-year weekly season and the exact target ISO week. A median annual ISO-week curve should reduce long-lag MAE by giving a robust, target-week-specific seasonal level and by producing different forecasts for different long-lag target weeks, directly addressing repeated predictions.",
      "rationale": "The supplied long_lag case has last observed 2024-04-27=151, target 2024-11-16, gap 203, and calendar row 2023-11-18=360, a same-week seasonal level that an annual ISO-week median can use instead of persistence or a prior-year-only window.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If issue_date is present, keep rows with date <= issue_date. If no rows remain, write 0. Let last_date and last_val be the final row and gap_days=(target_end_date-last_date).days. If gap_days <= 28: prediction=last_val. Else: target_week=int(target_end_date.isocalendar()[1]); for each history date compute week=int(date.isocalendar()[1]). Candidate rows are rows with week==target_week. If any exist, prediction=median(admissions). Else for offset in 1,2,3,4, select rows with min(abs(week-target_week),52-abs(week-target_week))<=offset; use the median of the first nonempty offset. If still empty, prediction=median(all admissions). If no finite admissions exist, prediction=0. Clamp to 0 and require finite. Write ./working/prediction.json with the prediction number. Deterministic and O(rows).",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "gap_days=203 from 2024-04-27 to 2024-11-16 selects the annual ISO-week branch; the target ISO-week candidate set includes 2023-11-18 (360), so the output is a finite nonnegative median-based seasonal forecast, not the last observed 151."
      }
    }
  ]
}