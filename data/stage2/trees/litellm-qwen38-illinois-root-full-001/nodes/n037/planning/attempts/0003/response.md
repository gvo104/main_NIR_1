{
  "directions": [
    {
      "title": "Log1p seasonal HW for short-lag in-season forecasts",
      "hypothesis": "When short-lag origins have low, rapidly rising in-season admissions, additive Holt-Winters assumes fixed seasonal offsets and may understate proportional ramp. Fitting additive ExponentialSmoothing on log1p admissions for resampled n_obs >= 105 and lag_days <= 21 should capture recent scale better and reduce MAE on the 28 short-lag origins, especially early-season ramp weeks.",
      "rationale": "Ancestor n007 shows additive HW improved over persistence, but the short_lag fixed input's recent ramp 2024-10-05=2, 2024-10-12=1, 2024-10-19=5, 2024-10-26=12, 2024-11-02=27, and 2024-11-09=34 indicates variable seasonal amplitude that additive offsets discard.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse dates, sort, deduplicate, and keep only rows on or before issue_date. Resample to W-SAT from first to last observed date, linear interpolate then ffill. Let target_end_date, last_obs_date, lag_days, and steps = max(1, lag_days//7) if lag_days>0 else 0. If max(y)<=0, write 0. If lag_days<=21 and resampled n_obs>=105, fit ExponentialSmoothing on np.log1p(y) with trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'; forecast steps and set hw = expm1(forecast[-1]). If the fit or forecast is nonfinite, fall back to the parent additive HW (seasonal when n_obs>=105, damped trend otherwise). Otherwise use parent HW. The fitted model uses only history up to last_obs_date and the horizon is the calendar number of weeks to target_end_date. Compute the parent peak-ratio SN: nearest history date to target_end_date-364d; if distance>14 set sn=hw; else scale = peak(current Oct-Apr season)/peak(prior Oct-Apr season), with fallback to last_obs/ly_ref if either season has fewer than 4 observations, and scale=1 when any denominator is zero; sn=max(0, ly_target*scale). Blend: if lag_days<=21 use w_hw=0.8 and w_sn=0.2; else w_hw=0.5 and w_sn=0.5. Write max(0, finite forecast) to ./working/prediction.json. Use deterministic statsmodels defaults; no network or randomness. Fallbacks: if log1p fit fails use parent additive HW; if fewer than 20 rows use mean of last min(4,n) for hw and sn=hw; if denominators are zero use scale=1.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2023-11-25",
          "2024-11-02",
          "2024-11-09"
        ],
        "expected": "short_lag triggers the log1p seasonal-HW branch (resampled n_obs >= 105, lag_days 14 <= 21), uses 2023-11-25 value 102 as the seasonal-naive anchor, and writes a finite nonnegative prediction."
      }
    },
    {
      "title": "Long-lag robust season-ratio seasonal template",
      "hypothesis": "For long-lag origins, the parent's damped-trend HW extrapolates 23-29 weeks from the end of the observed season and is blended at 0.5, diluting the previous-season same-week signal. Using a shrunken robust season-intensity ratio and increasing the seasonal-naive weight for lag_days > 100 should reduce MAE on the 7 long-lag origins by anchoring the forecast to the previous season's observed week.",
      "rationale": "Ancestor n037 improved by replacing tail-to-tail scaling with peak-ratio, but a single peak remains sensitive; long_lag has history_rows 83 (<105), last_obs 2024-04-27=86, target lag 203 days, so parent HW uses damped trend without seasonality while calendar row 2023-11-18=72 anchors the target's previous-season week.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse dates, sort, deduplicate, and keep rows on or before issue_date. Parse target_end_date, last_obs_date, lag_days. Compute parent HW as in parent: resample W-SAT, interpolate; if n_obs>=105 use additive seasonal HW else damped trend; steps = max(1, lag_days//7) if lag_days>0 else 0; if steps=0 hw=last_obs. Compute seasons by get_season_year (Oct-Apr). Current season is the season containing last_obs_date; prior season is current-1. If lag_days <= 21, keep parent peak-ratio SN and parent 0.8/0.2 blend. If lag_days > 21, build robust season aggregates: for current and prior seasons require at least 4 observations; peak = max, total = sum. If both counts >=4 and peak_prior>0 and total_prior>0, ratio_peak=peak_current/peak_prior, ratio_total=total_current/total_prior, geo=sqrt(ratio_peak*ratio_total), robust_scale=0.65*1.0 + 0.35*clip(geo,0.5,2.0). If any count<4 or denominator is zero, robust_scale=1.0. Compute ly_target nearest to target_end_date-364d; if distance>14 set sn=hw; else sn=max(0, ly_target*robust_scale). Blend: if lag_days<=21 w_hw=0.8,w_sn=0.2; elif lag_days<=100 w_hw=0.5,w_sn=0.5; else w_hw=0.2,w_sn=0.8. forecast = w_hw*hw + w_sn*sn, clamped to >=0 and replaced with last_obs if nonfinite. Use only history dates <= last_obs_date for all aggregates. Fallbacks: zero peak_prior or total_prior gives robust_scale=1; ly_target missing >14 gives sn=hw; fewer than 20 rows uses mean last min(4,n) for hw and sn=hw. Use deterministic settings and write finite nonnegative prediction to ./working/prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-04-29",
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "long_lag triggers the long-lag SN-heavy branch (lag_days 203 > 100, history_rows 83 < 105), uses 2023-11-18 value 72 as ly_target and includes 2023-04-29 value 19 in the prior-season aggregate; prediction is finite nonnegative."
      }
    }
  ]
}