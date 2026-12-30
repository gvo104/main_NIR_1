{
  "directions": [
    {
      "title": "Short-lag weekly seasonal ETS",
      "hypothesis": "At 14-day lag, weekly influenza admissions are affected by the current short-term trajectory and the prior-year seasonal peak. A fitted weekly seasonal state-space model can use all 111 short_lag rows, including the rise from 2024-10-19=135 to 2024-11-09=347, rather than only 2023-11-25=701 and one current/prior week. This should reduce repeated fallback or persistence predictions and lower MAE on short-lag origins when recent weeks and the prior seasonal shape are informative.",
      "rationale": "Parent short branch uses A_t=701 at 2023-11-25, last=347 at 2024-11-09, and A_l=462 at 2023-11-11, discarding earlier recent weeks 2024-10-19=135, 2024-10-26=113, and 2024-11-02=101; the repeated_predictions diagnostic suggests a stateful seasonal estimate is preferable.",
      "implementation_instructions": "Replace the parent's isinstance scalar filter with pd.to_numeric(errors='coerce'); parse dates, drop nonfinite admissions, clip negative values to 0, sort by date. If empty, prediction=0. Let last_date/last_value; if target_end_date <= last_date, prediction=last_value. Else lag=(target_end_date-last_date).days and steps=max(1, int(round(lag/7))). If lag<=28, len(df)>=104, and steps<=13, fit statsmodels.tsa.holtwinters.ExponentialSmoothing on the weekly series with seasonal_periods=52, trend='add', damped_trend=True, seasonal='add', initialization_method='estimated', enforce_stationarity=False; prediction=max(0, forecast(steps)[-1]). If the fit or forecast is nonfinite, use the damped ratio fallback: A_t nearest target_end_date-364d within 7d; A_l nearest last_date-364d within 7d; if A_t>0 and A_l>0, prediction=A_t*(1+0.5*(min(2,max(0.5,last_value/A_l))-1)); else prediction=A_t if A_t>0 else last_value. If lag>28, use A_t nearest target_end_date-364d within 7d, else nearest target_end_date-365d within 28d; if valid use A_t else last_value. Write finite nonnegative JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2023-11-11",
          "2023-11-25",
          "2024-11-09"
        ],
        "expected": "last row 2024-11-09=347, target 2024-11-23 is 14 days later, history_rows=111, so steps=2 and the seasonal ETS branch is taken, producing a finite nonnegative forecast instead of fallback."
      }
    },
    {
      "title": "Long-lag current-season scaled prior-year anchor",
      "hypothesis": "For long-lag origins (161-203 days), the latest spring observation carries current-season intensity information that a prior-year-only anchor discards. In long_lag, 2024-04-27=266 versus 2023-04-29=137 indicates a stronger current season; damped scaling of prior-year target 2023-11-18=652 by this ratio should make the long-lag forecast depend on the current season and reduce repeated prior-year anchors.",
      "rationale": "Parent long branch anchors on the nearest prior-year target week (652 at 2023-11-18) and ignores the visible current-season signal in the latest rows, especially 2024-04-27=266 versus prior-year 2023-04-29=137; the repeated_predictions diagnostic is consistent with relying on a single stale anchor.",
      "implementation_instructions": "Parse history.csv robustly with pd.to_numeric(errors='coerce') rather than isinstance on NumPy scalars; parse dates, drop nonfinite, clip negative values to 0, sort. If empty, prediction=0. Let last_date/last_value; if target_end_date <= last_date, prediction=last_value. Else lag=(target_end_date-last_date).days. If lag<=28: A_t nearest target_end_date-364d within 7d; A_l nearest last_date-364d within 7d; if A_t>0 and A_l>0, ratio=min(2,max(0.5,last_value/A_l)), prediction=A_t*(1+0.5*(ratio-1)); else prediction=A_t if A_t>0 else last_value. If lag>28: A_t nearest target_end_date-364d within 7d, else nearest target_end_date-365d within 28d; A_l nearest last_date-364d within 7d. If A_t>0 and A_l>0, ratio=min(2,max(0.5,last_value/A_l)), prediction=A_t*(1+0.5*(ratio-1)). If A_l<=0 or missing but A_t>0, prediction=A_t. If A_t missing/zero, prediction=last_value. Clip to 0, ensure finite, write JSON.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "last row 2024-04-27=266, lag_days=203, A_t=652 at 2023-11-18 and A_l=137 at 2023-04-29 are found, so scaled-anchor branch is taken and prediction is finite nonnegative, not unscaled 652."
      }
    }
  ]
}