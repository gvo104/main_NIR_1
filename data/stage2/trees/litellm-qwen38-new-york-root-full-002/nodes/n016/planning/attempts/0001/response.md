{
  "directions": [
    {
      "title": "Seasonal-anchor blend for short-lag Holt",
      "hypothesis": "Weekly NY flu admissions retain annual phase, but the short-lag Holt branch uses only recent trend and discards the value 364 days before target. For the 28 14-day origins, blending Holt with a target-364 anchor scaled by a recent 364-day ratio should reduce MAE when the latest weeks are low, noisy, or rapidly changing, while leaving long-lag logic unchanged.",
      "rationale": "short_lag recent_rows show 2024-11-09=55 after 7,0,5,7,15, while calendar_rows provide 2023-11-25=178 and 2023-11-11=88; this annual phase signal is currently discarded in the h<=8 branch.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date; target_end_date from task. Let y be admissions and dates be the observed Saturday dates. Compute h=max(1, round((target_end_date-last_obs).days/7)). If len(y)<4, prediction=max(y[-1],0). For h<=8: (1) keep the parent Holt forecast holt_fc using the same alpha/beta grid and h steps, clamped nonnegative. (2) anchor=target_end_date-364 days; seasonal_base=mean of y for dates within +/-7 days of anchor; if none, use the nearest date; if no dates, use median of the last up-to-4 weeks. (3) ratio: for each of the last up-to-6 weeks, find an observation 364 days earlier within +/-3 days; if current>0 and prior>0, add current/prior. If at least 3 ratios are available, ratio=median(ratios) capped to [0.25,4]; otherwise ratio=1. Zero denominators are ignored. (4) seasonal_fc=max(0, seasonal_base*ratio). (5) prediction=0.5*holt_fc+0.5*seasonal_fc. If seasonal_base is missing or <=0, use holt_fc; if holt_fc is unavailable, use max(y[-1],0). Ensure the final value is finite and nonnegative. All ratio pairs use only released history and match the same calendar week as the target horizon.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2024-11-02"
        ],
        "expected": "h=(2024-11-23-2024-11-09)/7=2, so short-lag branch runs; target-364 anchor 2023-11-25=178 is within +/-7 days, so seasonal_fc uses 178*ratio and the output is a finite nonnegative Holt/seasonal blend."
      }
    },
    {
      "title": "Phase-matched YoY ratio for long lag",
      "hypothesis": "Parent's long-lag ratio uses the last 30 weeks, mixing spring and fall phases. For 161-203 day gaps, a late-April ratio can inflate a November forecast. Restricting ratio evidence to +/-4 weeks around target-364, with shrinkage and cap, should lower MAE on the 7 long origins; if phase evidence is weak, the forecast reverts to the unscaled seasonal analogue.",
      "rationale": "long_lag shows 2024-04-27=163 versus 2023-04-29=37, a spring intensity pair, while the target analogue is 2023-11-18=123; ancestor n016 MAE 308.71 is worse than n007 289.14 after adding the broader YoY scaling.",
      "implementation_instructions": "Read history/task, sort by date, compute h=max(1, round((target_end_date-last_obs).days/7)). If len(y)<4, prediction=max(y[-1],0). For h>8: anchor=target_end_date-364 days. seasonal_base=mean of y within +/-14 days of anchor; if none, nearest date; if none or <=0, use the parent Holt forecast h steps clamped nonnegative, or max(y[-1],0) if unavailable. Phase ratio window=dates within +/-28 days of anchor. For each observation d in that window with x>0, find d-364 within +/-3 days with prior z. If z>0, add x/z; zero or missing denominators are ignored. If at least 3 ratios are available, raw=median(ratios), confidence=min(1, count/4), ratio=1+(raw-1)*confidence, capped to [0.5,2.0]; otherwise ratio=1. prediction=max(0, seasonal_base*ratio); ensure finite. The phase window uses only historical rows released by issue_date and matches the target's calendar phase, not the latest spring data.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "h=(2024-11-16-2024-04-27)/7=29, so long-lag branch runs; phase ratio window centered on 2023-11-18 includes 123 and excludes the April pair 163/37; if <3 valid phase ratios, ratio=1 and output is finite nonnegative."
      }
    }
  ]
}