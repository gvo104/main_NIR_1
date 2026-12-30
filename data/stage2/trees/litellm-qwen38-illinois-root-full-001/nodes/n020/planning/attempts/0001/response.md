{
  "directions": [
    {
      "title": "Bounded backtested lag-stratified seasonal Ridge",
      "hypothesis": "The parent's huge MAE can be reduced by keeping its lag-stratified seasonal features but preventing unbounded expm1 extrapolation and gating the learned output with a recent same-lag backtest. When the seasonal anchor is present, the bounded forecast should stay near previous-year and last-observation estimates; when not, it reverts to those simple signals.",
      "rationale": "n020 has MAE 1187735 versus n003 275 and n009 466, while its source fits Ridge on log1p features, applies expm1, and only falls back when the current lag group has fewer than 50 rows or x_t364 is missing, leaving an unbounded finite extreme path.",
      "implementation_instructions": "1) Read ./input/task.json and ./input/history.csv, sort by date, keep date <= issue_date; if empty write 0. 2) gap = (target_end_date - last_date).days; choose current_L from [14,161,168,175,182,189,196,203] exactly or nearest within 3 days; if none, use previous-year target if available else last else 0. 3) Build current-L training rows for historical target dates d where d-L and d-364 are available: features [value(d-L), value(d-364), value(d-L-364 or 0)], y=log1p(value(d)). All features are before d, matching horizon L; live features use last_date as approximately d-L and target_end_date-364 as d-364. 4) For any target d, let last_for_d be latest obs <= d-L (live: last_date). Compute ratio(d) from up to 3 latest dates <= last_for_d that have paired values 364 days earlier (nearest within 3 days): ratio=mean(current)/mean(paired previous year); if no pairs or denominator 0 then 1, clipped [0.25,4]. Candidates: last_for_d; prev=value(d-364); prev*ratio(d); Ridge prediction. For Ridge, standardize features with std=0 -> 0, fit on current-L rows with target date < d for backtest or all current-L rows for live; predict log1p, expm1; omit Ridge if fewer than 10 rows. 5) Cap each candidate to [0, 4*max(1, last_for_d, prev if finite else 0)] and replace nonfinite by last_for_d then 0. 6) Backtest on the 12 most recent current-L targets with at least 5 training rows before them; select candidate with lowest MAE, with ties choosing the earlier candidate. If no valid backtest, choose prev if available else last. Write selected finite nonnegative forecast.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "gap=14, so current_L=14; with 2024-11-09=34 and 2023-11-25=102, the selected capped candidate is finite, nonnegative, and <=4*max(34,102)=408."
      }
    },
    {
      "title": "Bounded year-over-year ratio prior for long gaps",
      "hypothesis": "For 161-203 day origins, same-lag Ridge usually has too few rows and the parent fallback discards recent year-over-year level. A bounded previous-year target scaled by recent paired ratios should improve long-gap MAE and avoid untrained long-lag Ridge without changing the output interface.",
      "rationale": "Validation has seven origins at 161-203 days; fixed long_lag has gap 203, only 83 history rows, previous-year target 2023-11-18=72, and recent April 2024 values that the parent's simple fallback would ignore.",
      "implementation_instructions": "1) Read ./input/task.json and ./input/history.csv, sort by date, keep date <= issue_date; if empty write 0. 2) gap = (target_end_date - last_date).days. Define ratio_recent from up to 3 latest dates that have paired values 364 days earlier (nearest within 3 days): ratio=mean(current)/mean(paired previous year); if no pairs or denominator 0 then 1; clip to [0.25,4]. prev_target = value(target_end_date-364) with nearest-within-3-days tolerance. 3) If gap <= 21, seasonal = prev_target*ratio_recent if prev_target available else last; forecast = 0.5*last + 0.5*seasonal. If 22 <= gap <= 60, forecast = 0.7*seasonal + 0.3*last. If gap > 60, forecast = seasonal if prev_target available else last. 4) Cap forecast to [0, 4*max(1, last, prev_target if available else 0, seasonal if available else 0)] and ensure finite nonnegative. 5) Write JSON. Only observations <= issue_date are used; no target observations are accessed.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27",
          "2023-04-29"
        ],
        "expected": "gap=203, so long branch is used; previous-year target 2023-11-18=72 is present, and recent pair 2024-04-27=86 / 2023-04-29=19 is available, so with ratio clipped to [0.25,4] prediction is finite nonnegative <=288; if denominator zero it equals 72."
      }
    }
  ]
}