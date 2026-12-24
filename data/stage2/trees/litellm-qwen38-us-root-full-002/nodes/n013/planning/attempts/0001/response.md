{
  "directions": [
    {
      "title": "Bounded short-lag prior-year ratio blended with naive",
      "hypothesis": "For 14-day origins, the prior-year target week scaled by the current/prior ratio at the last observed week carries seasonal level. Blending 50% with the last observation should reduce naive underprediction during rise and limit trend-like overshoot when the season is flat.",
      "rationale": "The parent ignores the seasonal anchor for short lags and uses naive unless the last three values are strictly increasing; n001 naive also had lower MAE than the trend ancestors. Fixed short_lag has 2024-11-09=2516, 2023-11-11=2776, and 2023-11-25=4387, giving a usable ratio of 0.906.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date. If empty write 0. Let target=target_end_date, last_date=last date, last_y=last admissions, gap=(target-last_date).days; if gap<=0 pred=last_y. Helper prev(d): exact d, else nearest within 7 days, else median of dates within d-4 weeks to d+4 weeks, else None. If 0<gap<=21: anchor=prev(target-52 weeks); base=prev(last_date-52 weeks). If anchor missing/<=0 or base missing/<=0, pred=last_y. Else r=last_y/base; if r nonfinite/<=0, pred=last_y; else r=clip(r,0.5,2.0), seasonal=anchor*r, pred=0.5*last_y+0.5*seasonal. If gap>21 use the parent seasonal anchor (exact target-52 weeks, nearest 7 days, median 48-56 weeks, last_y, 0). Final prediction=max(0, finite), write JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "short-lag blend branch: anchor=4387 at 2023-11-25, base=2776 at 2023-11-11, clipped ratio=2516/2776≈0.906, prediction≈0.5*2516+0.5*4387*0.906≈3246."
      }
    },
    {
      "title": "Bounded long-lag severity blend around prior-year target",
      "hypothesis": "For 161-203 day origins, the prior-year target week is stable but may miss current-season severity. Blending 50% with a clipped latest-week current/prior ratio should improve long-lag MAE when the current season is stronger or weaker while capping prevents overforecast from sparse spring data.",
      "rationale": "Fixed long_lag shows the latest available 2024-04-27=2337 versus the same prior-year week 2023-04-29=909, while the prior target 2023-11-18=3422. The parent's long-lag anchor alone discards this current-season intensity signal.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date. If empty write 0. Let target, last_date, last_y, gap as above; if gap<=0 pred=last_y. If gap>21: anchor=prev(target-52 weeks) using exact, nearest 7 days, median 48-56 weeks; if anchor missing/<=0 use last_y or 0. base=prev(last_date-52 weeks). If base missing/<=0, pred=anchor. Else r=last_y/base; if r nonfinite/<=0 pred=anchor; else r=clip(r,0.5,2.0), pred=0.5*anchor+0.5*anchor*r. For gap<=21 use naive pred=last_y, not the parent monotonicity trend, because n001 naive outscored the trend ancestors. Final prediction=max(0, finite), write JSON.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "long-lag severity branch: anchor=3422 at 2023-11-18, clipped ratio=clamp(2337/909,0.5,2.0)=2.0, prediction=0.5*3422+0.5*3422*2.0=5133."
      }
    }
  ]
}