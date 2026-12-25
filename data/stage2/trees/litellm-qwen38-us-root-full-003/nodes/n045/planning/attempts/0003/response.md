{
  "directions": [
    {
      "title": "Short-lag prior-year growth-ratio analog",
      "hypothesis": "For gap <= 28 days, the current season's latest level relative to the same prior-year week and the prior year's one-week growth shape are signals discarded by the parent's fixed 0.6/0.4 blend. Scaling the prior-year target anchor by the latest current/prior-year ratio should improve the 28 short-lag origins when the current season is already established, especially in rising early-season weeks.",
      "rationale": "The short_lag case shows 2024-11-09=2516, 2023-11-11=2776, and 2023-11-25=4387, giving a usable current/prior ratio and prior-year growth factor.",
      "implementation_instructions": "Read task.json and history.csv, parse dates, sort, keep date <= issue_date and date < target_end_date. If empty, predict 0. Let y_last be the last row and gap=(target_end_date-last_date).days. If gap <= 28: find prev_last near last_date-364d within 7 days (exact first, then min |days|, earlier date on ties); find prev_target near target_end_date-364d within 7 days. If prev_last exists and prev_last > 0, set ratio=prev_target/prev_last, clip ratio to [0.25, 4.0], and forecast=y_last*ratio. If prev_last is missing or zero, use the parent short-lag fallback: 0.6*y_last+0.4*prev_target if prev_target exists, else y_last. If gap > 28, preserve the parent long-lag branch: use the nearest row within 7 days of target_end_date-364d, else y_last. Replace nonfinite or negative values with 0 and write prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short-lag branch; forecast = 2516 * 4387 / 2776, approx 3976.1, finite and greater than the parent's 3264.4."
      }
    },
    {
      "title": "Long-lag prior-year local weekly ensemble",
      "hypothesis": "For gap > 28 days, the latest observations are from a different season, so the target's seasonal state should come from the prior-year week nearest target_end_date. A small inverse-distance-weighted window around that prior-year anchor should reduce single-week noise on the 7 long-lag origins while preserving the parent's correct seasonal anchor.",
      "rationale": "The long_lag case has last observation 2024-04-27=2337, target gap 203 days, and an available prior-year anchor 2023-11-18=3422, showing the current level is not same-season while the previous-year anchor is relevant.",
      "implementation_instructions": "Read task.json and history.csv, parse dates, sort, keep date <= issue_date and date < target_end_date. If empty, predict 0. Let y_last be the last row and gap=(target_end_date-last_date).days. If gap > 28: candidate=target_end_date-364d. Select rows within 7 days of candidate; if none, select within 14 days. If none, forecast=y_last. For selected rows, weight=1/(1+abs_days); if an exact match exists, multiply its weight by 4. forecast=sum(weight*admissions)/sum(weight). If sum(weight)==0 or nonfinite, forecast=y_last. If gap <= 28, preserve the parent short-lag blend: 0.6*y_last+0.4*prev_target if a row within 7 days of target_end_date-364d exists, else y_last. Clip to nonnegative finite and write prediction.json.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "long-lag branch; the previous-year candidate 2023-11-18 with admissions 3422 is found, so the y_last=2337 fallback is not used and prediction is finite nonnegative."
      }
    }
  ]
}