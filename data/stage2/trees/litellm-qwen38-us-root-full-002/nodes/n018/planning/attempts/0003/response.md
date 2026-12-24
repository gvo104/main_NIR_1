{
  "directions": [
    {
      "title": "Short-lag damped-trend/seasonal-ratio ensemble",
      "hypothesis": "For w<=4, the 14-day lead can use both recent momentum and prior-year seasonal shape. A 50/50 ensemble of the parent damped trend and a previous-year target scaled by current/previous-year ratio should lower MAE when the prior-year dates exist and the ratio is not extreme, and fall back to the parent trend otherwise.",
      "rationale": "short_lag contains 2024-11-09=2516, 2023-11-11=2776, and 2023-11-25=4387, so both a current trend and a prior-year seasonal target are available at the measured lead.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If no rows, prediction=0. If one row, use its admissions. Compute w=(target_end_date-last_date).days/7. If w<=4: compute parent damped trend with m=min(6,n), OLS slope on x=0..m-1, phi=0.5, damped_sum=phi*(1-phi**w)/(1-phi), trend=max(0,last_value+slope*damped_sum). Compute seasonal estimate: ta=target_end_date-364 days, cp=last_date-364 days; choose rows with minimum absolute date difference to ta and cp (ties earliest). If both exist within 7 days and prior_value>0, ratio=last_value/prior_value clipped to [0.25,4], seasonal=max(0,target_value*ratio), prediction=0.5*trend+0.5*seasonal. Else prediction=trend. If w>4: retain parent long-lag: closest row to target_end_date-364 days plus one immediate predecessor/successor, unweighted mean. Clip final prediction to >=0 and ensure finite. Write ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "w=2 ensemble branch runs: damped trend=2516+434.4*0.75=2841.8; seasonal=4387*(2516/2776)=3976.1; prediction approx 3409.0, finite nonnegative."
      }
    },
    {
      "title": "Long-lag distance-weighted annual analogue",
      "hypothesis": "For w>4, the parent's unweighted 1-3 week analogue discards relative distance to the exact prior-year target date. Inverse-distance weighting should keep the closest prior-year week dominant while retaining smoothing, expected to improve the 7 long-lag origins without affecting short-lag origins.",
      "rationale": "Selected parent MAE 5449.520 is slightly worse than ancestor n008 MAE 5441.986 after the unweighted multi-week long-lag change, and long_lag places the prior-year target exactly on 2023-11-18=3422.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If no rows, prediction=0. If one row, use its admissions. Compute w=(target_end_date-last_date).days/7. If w<=4: retain the parent damped trend exactly. If w>4: analogue_date=target_end_date-364 days. Let i be the index minimizing abs(date-analogue_date), ties earliest. Candidate rows are i, i-1, and i+1 within bounds. For each candidate, weight=1/(1+abs(date-analogue_date).days/7.0). If sum_weights>0 and finite, prediction=sum(weight*admissions)/sum_weights; otherwise prediction=admissions at i. Clip final prediction to >=0 and ensure finite. Write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "w=(2024-11-16-2024-04-27)/7=29, so long-lag branch runs; analogue_date=2023-11-18, so the 2023-11-18 row (3422) gets weight 1.0, adjacent 7-day rows weight 0.5, and prediction is a finite nonnegative convex combination closer to 3422 than the unweighted mean."
      }
    }
  ]
}