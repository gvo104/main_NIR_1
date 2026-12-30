{
  "directions": [
    {
      "title": "Damped short-horizon trend with seasonal anchor",
      "hypothesis": "For 14-day origins, recent slope is informative but the parent's undamped OLS extrapolation can overshoot a transient weekly spike. Damping the slope increment while retaining the 52-week seasonal anchor should lower MAE when the last week jumps sharply but the jump is not yet a sustained level.",
      "rationale": "Parent code extrapolates with x_target=(n-1)+lag_days/7 and then blends 50/50 with the 364-day analogue. The short_lag recent rows 53, 17, 135, 113, 101, 347 give OLS slope 49 and R2 about 0.62, so the current method pushes a two-week ahead trend far beyond the last observation.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date and align all calculations to target_end_date. Let last_obs be the last row and lag_days=(target_end_date-last_obs_date).days. Find the seasonal anchor as the row closest to target_end_date-364 days; if the date gap exceeds 21 days set anchor=None. For lag_days<=28: n=min(6,len(df)); if n<3, use the parent fallback: last_obs if anchor is None, otherwise 0.8*last_obs+0.2*anchor. Otherwise fit OLS on the last n admissions with x=0..n-1. If Sxx==0, SS_tot==0, slope is nonfinite, or slope<=0, use the same parent fallback. If R2>=0.3, compute h=lag_days/7.0; if h>0 use damped_increment=0.9*(1-0.9**h)/(1-0.9), else 0; if nonfinite, use h. trend=intercept+slope*((n-1)+damped_increment); forecast=0.5*trend+0.5*anchor when anchor exists, else trend. For lag_days>28, keep the parent long branch: 0.2*last_obs+0.8*anchor, or last_obs if anchor is None. Clip the result to finite nonnegative and write ./working/prediction.json. Fallbacks: empty history writes 0; one row writes that row; zero denominators or nonfinite regression fall back to persistence/anchor blend; missing anchor removes the seasonal term.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "Damped short branch active: last obs 2024-11-09=347 and 364-day anchor 2023-11-25=701; damped_increment<2.0, so forecast=0.5*damped_trend+0.5*701, finite nonnegative and below the undamped parent."
      }
    },
    {
      "title": "Shrunk year-over-year scaling for long-lag anchor",
      "hypothesis": "For 161-203-day origins, the current year's level relative to the same calendar date last year indicates season intensity that the parent's fixed blend discards. A shrunk, capped ratio applied to the 52-week target anchor should improve MAE on long-lag origins when same-calendar anchors are available and nonzero.",
      "rationale": "long_lag supplies last obs 2024-04-27=266, same-calendar prior 2023-04-29=137, and target-364 anchor 2023-11-18=652. Current spring is about 1.9x prior spring, while the parent uses only 0.2*266+0.8*652=574.8.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date and compute last_obs and lag_days=(target_end_date-last_obs_date).days. For lag_days<=28, retain the parent's short-lag trend/anchor logic unchanged. For lag_days>28: find target anchor a as the row closest to target_end_date-364 days; if the gap exceeds 21 days set a=None. Find s as the row closest to last_obs_date-364 days; if gap>21 or s<=0 set ratio=1. Otherwise ratio=last_obs/s, clip ratio to [0.5, 2.0], and if nonfinite set ratio=1. Compute shrunk=1+(ratio-1)/3.0. If a is None, forecast=last_obs. Otherwise forecast=0.2*last_obs+0.8*(shrunk*a). Fallbacks: empty history writes 0; one row writes that row; zero denominator s<=0 forces ratio=1; missing target anchor falls back to last_obs; clip final forecast to finite nonnegative and write ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "Long scaled branch active: 2024-04-27=266, 2023-04-29=137, 2023-11-18=652; ratio=266/137>1 so shrunk>1, forecast=0.2*266+0.8*(shrunk*652), finite nonnegative and >574.8."
      }
    }
  ]
}