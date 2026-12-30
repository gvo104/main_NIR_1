{
  "directions": [
    {
      "title": "Short-lag blend of seasonal ratio and latest persistence",
      "hypothesis": "For gap<=30 origins, the latest admission is only two weeks before target and contains current-season state; the parent seasonal ratio discards it as a direct anchor. Blending 70% parent seasonal ratio with 30% latest persistence should reduce error from noisy prior-year target anchors while preserving seasonal timing, mainly on the 28 short-lag origins.",
      "rationale": "short_lag shows 2024-11-09=182 after a rise from 63 and 95, while prior-year anchors 2023-11-25=534 and 2023-11-11=427 imply a seasonal-ratio forecast near 227.6; a direct latest-value component can anchor the forecast to the current observed level.",
      "implementation_instructions": "Read task.json (issue_date, target_end_date) and history.csv; sort by date and keep rows with date <= issue_date and <= target_end_date. If empty output 0; if one row output its admissions. Compute last_date and latest. Define parent seasonal_ratio: target_ref=target_end_date-365d, target_anchor=nearest admissions within +/-14d else +/-28d else overall median; recent_ref=last_date-365d, recent_anchor=nearest within +/-14d else +/-28d else median; if recent_anchor>0 ratio=clip(latest/recent_anchor,0.1,5) else 1; seasonal=max(0,target_anchor*ratio). If (target_end_date-last_date).days <=30: prediction=0.7*seasonal + 0.3*latest. Else prediction=seasonal. Fallbacks: if an anchor is missing use the expanding-window/median rule above; if recent_anchor<=0 set ratio=1; if any value is nonfinite replace the final prediction with 0. Write one finite nonnegative number to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "gap=14 selects the short-lag blend; forecast = 0.7*(534*182/427)+0.3*182, approximately 213.9, finite nonnegative."
      }
    },
    {
      "title": "Long-lag recent-season mean ratio",
      "hypothesis": "For gap>90 origins, the latest week can be off the seasonal peak; long_lag declines from 339 to 150. Using the mean of the last six released weeks as the current-season level, instead of only the latest week, should give a more stable ratio to the prior-year same phase and reduce error on the seven long-lag origins while leaving short-lag behavior unchanged.",
      "rationale": "long_lag recent rows show a waning spring level: 2024-04-27=150 after 339,301,247,208,190; the parent uses only 150 in the ratio, whereas the six-week mean 239.17 better represents the observed current season.",
      "implementation_instructions": "Read task.json and history.csv; sort by date and keep rows with date <= issue_date and <= target_end_date. Empty -> 0; one row -> its value. Compute last_date and latest. If gap=(target_end_date-last_date).days >90: target_anchor=nearest admissions to target_end_date-365d within +/-14d else +/-28d else overall median; recent_anchor=nearest admissions to last_date-365d within +/-14d else +/-28d else median; current_level=mean(admissions of the last min(6,len(df)) rows); if recent_anchor>0 ratio=clip(current_level/recent_anchor,0.1,5) else ratio=1; prediction=max(0,target_anchor*ratio). Otherwise use the parent seasonal-ratio routine unchanged: ratio=clip(latest/recent_anchor,0.1,5) if recent_anchor>0 else 1, prediction=max(0,target_anchor*ratio). Fallbacks: if an anchor is missing use the expanding-window/median rule; if recent_anchor<=0 set ratio=1; if fewer than six rows are available use all available rows for current_level; if any value is nonfinite output 0. Write one finite nonnegative number to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "gap=203 selects the long-lag branch; forecast = 373*clip(((339+301+247+208+190+150)/6)/110,0.1,5), approximately 810.99."
      }
    }
  ]
}