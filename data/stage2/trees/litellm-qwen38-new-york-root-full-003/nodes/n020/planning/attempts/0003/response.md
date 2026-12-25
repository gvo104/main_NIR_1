{
  "directions": [
    {
      "title": "Short-lag seasonal-ratio persistence",
      "hypothesis": "For the 28 14-day-lag origins, the last released week is the strongest level signal, but persistence discards the prior-year week-to-week change from the last observed week to the target week. When the prior-year growth ratio is stable, scaling the last observation by that ratio should reduce short-lag MAE while preserving persistence behavior when the required prior-year rows are unavailable or zero.",
      "rationale": "In short_lag, the latest released row 2024-11-09 is 55, while calendar rows 2023-11-11=88 and 2023-11-25=178 show a prior-year two-week increase that parent persistence ignores.",
      "implementation_instructions": "Keep parent input parsing, sorting, lag_days calculation, long-lag analogue/sinusoid branch, and output format. Replace only the lag_days<=28 branch. Let last_date and last_y be the final history row. Use a 52-week calendar shift: target_prev=target_end_date-pd.Timedelta(days=364); last_prev=last_date-pd.Timedelta(days=364). Find the nearest history date to target_prev within 28 days (target_y) and to last_prev within 28 days (base_y); ties choose the earlier date. If both exist and base_y>0, ratio=target_y/base_y; ratio=min(max(ratio,0.25),4.0); pred=last_y*ratio. Else pred=last_y. If history is empty, pred=0. Clip pred=max(0.0,pred). Fallbacks: missing target_y or base_y, base_y=0, or empty history use persistence/zero; only rows dated before issue_date are used.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "lag<=28 branch; target prior analog 2023-11-25=178 and last prior analog 2023-11-11=88 are selected, denominator positive, so finite prediction=55*178/88=111.25."
      }
    },
    {
      "title": "Long-lag spring-scaled prior-year analogue",
      "hypothesis": "For the 7 161-203 day origins, the target is autumn peak while the latest observations are late spring. Parent's analogue uses only the nearest prior-year target week and discards the current-year spring level relative to prior-year spring. A shrunk, capped interannual spring scale applied to the prior-year target analogue should improve long-lag MAE when the current season's level is shifted relative to last year.",
      "rationale": "In long_lag, latest row 2024-04-27 is 163, while calendar rows 2023-04-29=37 and 2023-11-18=123 show a current-versus-prior spring contrast and an autumn analog that parent would use without scaling.",
      "implementation_instructions": "Keep parent input parsing, sorting, short-lag persistence, sinusoid fallback, and output format. Replace only the lag_days>28 branch. Let last_date and last_y be the final history row. Compute base as the nearest history date to target_end_date-pd.Timedelta(days=364) within 21 days; if absent, use the parent sinusoid fallback. If base exists, compute prior_date=last_date-pd.Timedelta(days=364) and find the nearest history date within 28 days (prior_y); ties choose the earlier date. If prior_y>0: raw=last_y/prior_y; r=1+0.5*(raw-1); r=min(max(r,0.5),2.0); pred=base*r. Else r=1 and pred=base. If no base, use sinusoid fallback. Clip pred=max(0.0,pred). Fallbacks: empty history->0; missing prior_y or prior_y=0->unscaled base; missing base->sinusoid; zero denominator explicitly handled.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "lag>28 branch; base 2023-11-18=123, current 2024-04-27=163, prior 2023-04-29=37; raw ratio 4.405, capped shrink r=2.0, finite prediction=246.0."
      }
    }
  ]
}