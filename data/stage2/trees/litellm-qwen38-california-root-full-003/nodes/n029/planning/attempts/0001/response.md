{
  "directions": [
    {
      "title": "Stability-weighted undamped trend-seasonal blend",
      "hypothesis": "For the 28 short-lag origins, recent admissions carry directional momentum. Removing the fixed 0.5 seasonal weight and damping, and giving the undamped OLS trend higher weight when its local fit is stable, should reduce overshoot/undershoot bias and lower MAE versus the parent while retaining a prior-year hedge.",
      "rationale": "Ancestor path shows n005 undamped trend MAE 508.5, n013 corrected blend 511.4, and parent n029 damped 50/50 blend 519.4, indicating the added damping and equal seasonal weighting hurt overall performance.",
      "implementation_instructions": "Read task.json and history.csv, sort by date. Let last_date be max date and lag=(target_end_date-last_date).days. If lag<=28 and len>=3: take last n=min(6,len) rows, x=0..n-1, y=admissions, fit OLS y=a+b*x; steps=0 if lag==0 else max(1, int(round(lag/7))); trend=a+b*(n-1+steps). Find seasonal row closest to target_end_date-364 within 14 days; if missing use median of rows within 180 days of target-364, else overall median. Compute R2=1-ss_res/ss_tot; if ss_tot<1e-8 set R2=1 when ss_res<1e-8 else 0.5. w=0.30+0.60*clip(R2,0,1); if steps>=2 w*=0.95. prediction=w*trend+(1-w)*seasonal if seasonal exists else trend. If trend is nonfinite or negative, use seasonal if finite else mean. If len<3 use seasonal or overall mean. For lag>28 use the seasonal anchor with the same fallbacks. Empty history predicts 0; final value is clipped to finite nonnegative. No exogenous or future data; OLS uses only released rows and the calendar-derived horizon.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02",
          "2023-11-25"
        ],
        "expected": "lag 14 enters short-lag branch; trend is fitted on last six rows ending 2024-11-09, 2-step OLS trend is about 184.3, seasonal 2023-11-25=459, stability weight >0.5, so prediction is in (184,317)."
      }
    },
    {
      "title": "Ratio-to-prior-year seasonal scale",
      "hypothesis": "Parent discards the prior-year seasonal curve and current-season intensity. For short-lag active-season origins, multiplying the prior-year target-week value by the most recent current/prior-year same-week ratio should align level with the current season, reducing bias when the prior-year target is high or low relative to now.",
      "rationale": "short_lag provides 2023-11-25=459 for target and a valid recent match 2024-11-09=142 versus 2023-11-11=231, an observed current/prior intensity of about 0.62 that the parent's fixed trend/seasonal blend does not exploit.",
      "implementation_instructions": "Read and sort history. Compute target_seasonal as the row closest to target_end_date-364 within 14 days; if none, use median of rows within 30 days of target day-of-year from the prior year, else overall median. If lag<=28 and target_seasonal exists: current=last row; prior=row closest to current_date-364 within 7 days. If prior exists and prior_adm>=max(20,0.25*target_seasonal) and prior_adm>0, ratio=current_adm/prior_adm; clip ratio to [0.25,3.0]; prediction=target_seasonal*clipped_ratio. If current_adm==0, use target_seasonal. If no valid ratio, prediction=target_seasonal. For lag>28 or target_seasonal missing, use target_seasonal if available, else prior-year day-of-year median, else overall median. Empty history predicts 0; zero denominators fall back to target_seasonal or median; final value is finite nonnegative. Uses only released rows and 364-day calendar alignment.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "lag 14 enters short-lag ratio branch; valid match 2024-11-09=142 vs 2023-11-11=231 gives scale 142/231≈0.615 applied to 2023-11-25=459, yielding prediction≈282.2."
      }
    }
  ]
}