{
  "directions": [
    {
      "title": "Recency-weighted multi-week seasonal ratio",
      "hypothesis": "For gap <=28, a recency- and denominator-weighted median of all current-season week-over-year ratios should retain the current season's scale better than the parent's [last_ratio,1,prev_ratio] median, reducing over-shrinkage and lowering MAE on the 28 short-lag origins when last-year denominators are moderate or small.",
      "rationale": "The fixed short_lag case has gap 14 and a clear current ratio 55/88=0.625 from 2024-11-09 to 2023-11-11, while the seasonal anchor is 178 on 2023-11-25; the parent's forced 1.0 prior can push the ratio toward 1 even when the latest year-over-year ratio is stable.",
      "implementation_instructions": "Required inputs: ./input/task.json and ./input/history.csv. Sort history by date; use only released rows; if empty, write 0. Compute last_date, last_val, gap_days=(target_end_date-last_date).days. If gap_days<=28: anchor = admissions value closest to target_end_date-364 days. For each of the last up to 8 rows (d_i,y_i), find the closest history date to d_i-364 days; if that last-year value y_ly>0, compute r_i=y_i/y_ly and age_weeks=(last_date-d_i).days/7; set weight w_i=exp(-age_weeks/2.0)*min(y_ly,100.0)/100.0 and clip r_i to [0.25,4.0]. If valid ratios exist and fewer than 3, add prior ratio 1.0 with weight 0.25. Use weighted median: sort by ratio, cumulative weight, select first ratio with cumulative >=0.5*total weight. If no valid ratio, ratio=1.0. seasonal_pred=anchor*ratio; if anchor missing or <=0, seasonal_pred=last_val. prediction=sqrt(max(seasonal_pred,0)*max(last_val,1)). If gap_days>28, keep the parent long-lag value closest to target_end_date-364. Force finite nonnegative and write.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap 14 enters short branch; 2024-11-09 value 55 and 2023-11-11 value 88 produce ratio 0.625 in the ratio pool, and 2023-11-25 value 178 is the seasonal anchor, so prediction is sqrt(178*ratio*55) with ratio derived from that pool."
      }
    },
    {
      "title": "Additive seasonal ETS with multi-year seasonal fallback",
      "hypothesis": "For origins with >=104 weekly rows, additive seasonal Holt-Winters with a 52-week period and no long-term trend can use the full observed seasonal level; for long gaps or short histories, a multi-year same-calendar median is more stable than the parent's single last-year value, reducing MAE on the 161-203-day origins.",
      "rationale": "Fixed long_lag has gap 203, 83 rows, last observation 2024-04-27, and a last-year target analog 2023-11-18=123; the parent uses only the closest last-year value and discards other available same-calendar years.",
      "implementation_instructions": "Required inputs: ./input/task.json and ./input/history.csv. Sort by date; use only released rows; if empty, write 0. Compute last_date, last_val, gap_days=(target_end_date-last_date).days, h_weeks=max(1,int(round(gap_days/7))). If gap_days<=28, compute parent_short using the supplied parent short-lag formula. If gap_days>28, build analogs: for k=1,2,... while target_end_date-364*k is not before first_date-14 days, select the closest row within 7 days (else closest within 14) and collect values; seasonal_median=median(analogs) if any, else median of target-month rows if available, else median of last 52 values, else last_val. If len(history)>=104: fit additive seasonal ETS (seasonal='add', trend=None, period/seasonal_periods=52, initialization estimated) on admissions and forecast h_weeks; if successful and finite, pred_ets=max(0,forecast[-1]), else pred_ets=None. If pred_ets exists, prediction=0.5*pred_ets + 0.5*(parent_short if gap_days<=28 else seasonal_median); otherwise prediction=parent_short if gap_days<=28 else seasonal_median. Force finite nonnegative; if no usable fallback, write 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap 203 selects long branch; with 83 rows <104 the ETS path is skipped; fallback uses same-calendar target analogs including 2023-11-18=123, and the prediction is that analog median, or 123 if only one analog is available, not 2024-04-27 persistence."
      }
    }
  ]
}