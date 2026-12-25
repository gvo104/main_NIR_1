{
  "directions": [
    {
      "title": "Zero-guarded capped short-lag ratio",
      "hypothesis": "For short-lag origins, the single-week seasonal ratio captures year-over-year intensity and is supported by the ancestor scores, but it can return zero when the prior target week or the latest week is zero, and it can overreact when the prior same-week denominator is tiny. Guarding zero cases and capping the multiplier should reduce MAE on short-lag onset origins while leaving confident ratio cases unchanged, so this is not a no-op revert to n009.",
      "rationale": "Parent MAE 334.04 is lower than trend 392.84 and 2-week ratio 384.37, so the single-week ratio is the base; the fixed short_lag recent rows include 0, 5, and 55 against prior values 88 and 178, showing sparse recent weeks can make the ratio zero or unstable.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, filter date <= issue_date, sort by date. If empty, write 0. Let last_date and recent_level be the last row; weeks_ahead=(target_end_date-last_date).days/7. If weeks_ahead>4, use the parent long-lag seasonal naive: closest admissions to target_end_date-Timedelta(days=364), fallback to mean admissions if none. If weeks_ahead<=4: S_target=closest admissions to target_end_date-Timedelta(days=364), fallback to mean admissions; S_recent=closest admissions to last_date-Timedelta(days=364), fallback 0. If S_target<=0: pred=recent_level if recent_level>0 else 0. Else if S_recent<=0: pred=S_target. Else if recent_level==0: pred=0.5*S_target. Else r=recent_level/S_recent; r=clip(r,0.25,3.0); w=0.6 if S_recent<10 else 1.0; pred=S_target*(w*r+(1-w)). Replace nonfinite values with 0, clamp >=0, and write finite JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "weeks_ahead=2 takes the short branch; 2024-11-09=55, S_target=2023-11-25=178, S_recent=2023-11-11=88; r=0.625, w=1, prediction=111.25."
      }
    },
    {
      "title": "Recency-weighted multi-season long-lag anchor",
      "hypothesis": "For long-lag origins, the target is 23-29 weeks beyond the last released observation, so calendar seasonality is the strongest available signal. The parent uses only the most recent prior-year target week, which is high-variance; recency-weighted averaging of all available prior-season target-week values should reduce variance and MAE on the seven long-lag origins, with fallback to the single prior value when only one anchor exists.",
      "rationale": "long_lag has target_lag_days=203, history_rows=83, last observation 2024-04-27=163, and supplied prior winter 2023-11-18=123, indicating that multiple same-week seasons are available in the history but the parent uses only one.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, filter date <= issue_date, sort by date. If empty, write 0. Let last_date be the final row and weeks_ahead=(target_end_date-last_date).days/7. If weeks_ahead<=4, use the parent short-lag single-week ratio: S_target=closest to target_end_date-Timedelta(days=364), S_recent=closest to last_date-Timedelta(days=364); if S_recent<=0 pred=S_target else pred=S_target*recent_level/S_recent; clamp. If weeks_ahead>4, collect anchors for k=1,2,3: anchor_date=target_end_date-pd.DateOffset(years=k), find the closest history date, and accept it if abs difference <=14d. If no anchors, pred=mean admissions (0 if all zero). If one anchor, pred=that value. If multiple anchors, assign weights 2,1,1 in k order, normalize, and pred=sum(weight*value)/sum(weight). Replace nonfinite values with 0, clamp >=0, and write finite JSON.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "weeks_ahead=29 takes the long branch; 2023-11-18 (123) is selected as the k=1 prior-season target-week anchor, while 2024-04-27 is only used to determine the branch."
      }
    }
  ]
}