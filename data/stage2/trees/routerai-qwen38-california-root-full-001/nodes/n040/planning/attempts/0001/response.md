{
  "directions": [
    {
      "title": "Short-lag damped seasonal ratio",
      "hypothesis": "The parent's 0.8*last + 0.2*py_target treats the prior-year value as a fixed level offset. A seasonal ratio (current/prior-year) captures whether this season is running above or below last year's pace, which is more informative for the target week. Damping with the last value at 50/50 controls ratio noise. Expected: modest MAE reduction on short-lag origins where the current season is consistently offset from last year.",
      "rationale": "In the short_lag case, 2024-11-09 (142) vs 2023-11-11 (231) gives ratio 0.615, meaning this season runs at ~62% of last year. The pure ratio forecast would be 0.615*459≈282, while the parent gives 0.8*142+0.2*459=205.4. The damped ratio (0.5*282+0.5*142≈212) sits between them and encodes the relative seasonal pace rather than a fixed offset.",
      "implementation_instructions": "Read task.json and history.csv, sort by date. If n==0 or no finite admissions, write 0. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28 (short-lag): (1) Compute prior_target = target_end_date - 364 days. (2) Find the closest finite historical row to prior_target within 14 days; if none, fall back to parent formula (0.8*last + 0.2*last if no py available). Let py_target = that row's admissions. (3) For each of the last 8 finite observations, compute its prior-year counterpart date (obs_date - 364 days). Find the closest finite historical row to that counterpart within 14 days. If found and its admissions > 0, record ratio = obs_admissions / counterpart_admissions. (4) If at least 2 valid ratios exist: median_ratio = median of ratios, ratio_forecast = median_ratio * py_target. prediction = 0.5 * ratio_forecast + 0.5 * last_val. (5) If fewer than 2 valid ratios: fall back to parent: prediction = 0.8 * last_val + 0.2 * py_target. If no py_target at all: prediction = last_val. If lag_days > 28 (long-lag): unchanged from parent (0.5*py + 0.5*last with 21-day tolerance). Final safety: clamp to max(0, prediction); if not finite, use median of finite admissions or 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "At least 2 valid ratio pairs exist (e.g., 2024-11-09/2023-11-11 = 142/231). The median ratio is < 1.0, so ratio_forecast < py_target (459). Prediction = 0.5*ratio_forecast + 0.5*142, which is > 142 (last_val) and < 459. Specifically prediction > 200 (parent gives 205.4; damped ratio gives ~212)."
      }
    },
    {
      "title": "Long-lag prior-year dominant blend",
      "hypothesis": "For long-lag origins (161-203 day gap), the last observation is from spring (end of flu season, ~150) while the target is in peak November. The spring value is from a different seasonal context and is a poor level indicator. Increasing the weight on the prior-year same-week value (which directly encodes the seasonal position) from 0.5 to 0.7 should reduce error on these 7 origins.",
      "rationale": "In the long_lag case, last_val=151 (April, post-peak) and py_val=360 (November, peak). The parent's 50/50 blend gives 255.5, which is dragged down by the spring value. A 0.7/0.3 blend gives 0.7*360+0.3*151=297.3, closer to the prior-year peak level which is the most directly comparable observation for a November target.",
      "implementation_instructions": "Read task.json and history.csv, sort by date. If n==0 or no finite admissions, write 0. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28 (short-lag): unchanged from parent (0.8*last + 0.2*py_target with 14-day tolerance; fallback to last_val). If lag_days > 28 (long-lag): (1) Compute prior_date = target_end_date - 364 days. (2) Find the closest finite historical row to prior_date within 21 days. If found: py_val = its admissions. prediction = 0.7 * py_val + 0.3 * last_val. (3) If no prior-year row within 21 days: prediction = last_val (persistence fallback). Final safety: clamp to max(0, prediction); if not finite, use median of finite admissions or 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "prior_date = 2024-11-16 - 364 = 2023-11-18, which matches a calendar row (360). py_val=360, last_val=151. Prediction = 0.7*360 + 0.3*151 = 297.3. This is > 255.5 (parent's 50/50) and > last_val (151), confirming the prior-year dominant branch is taken."
      }
    }
  ]
}