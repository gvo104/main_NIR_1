{
  "directions": [
    {
      "title": "Revert short-lag to persistence",
      "hypothesis": "Linear trend extrapolation over 6 weeks overshoots at a 14-day horizon, especially near seasonal turning points. The last observation is the most informative single predictor when the gap is only 2 weeks. Reverting the short-lag branch to persistence should recover the MAE level of n011 (~516) from the current 567.",
      "rationale": "Ancestor n011 (persistence for short-lag, seasonal median for long-lag) achieved MAE 515.63, while the parent n024 (linear trend for short-lag) regressed to 567.05. The 28 short-lag origins (gap=14d) dominate the score, so fixing this branch has the largest impact.",
      "implementation_instructions": "Read task.json and history.csv as in the parent. Compute gap_days = (target_end_date - last_obs_date).days. If gap_days <= 28: prediction = float(last_obs_val). If gap_days > 28: keep the parent's seasonal median logic unchanged (cand = target_end_date - 364d; median of rows within ±14d of cand; fallback to ±28d; then overall median). Clamp to max(0, prediction). Ensure finite. Write to ./working/prediction.json. No new inputs required beyond what the parent already reads.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"],
        "expected": "gap_days = (2024-11-23 - 2024-11-09).days = 14 <= 28, so the short-lag branch is taken and prediction equals the last observation value 142.0."
      }
    },
    {
      "title": "Long-lag: nearest prior-year observation with damped YoY adjustment",
      "hypothesis": "For long-lag origins (gap 161-203d), the single observation nearest to target_end_date - 364d is more precisely seasonally aligned than the median of a ±14d window, which can mix observations from different phases of the seasonal curve. Additionally, if a second prior-year anchor (target_end_date - 728d) is available, a damped year-over-year ratio can capture whether flu intensity is trending up or down, improving the baseline.",
      "rationale": "The parent's long-lag branch uses median of ±14d around the prior-year candidate. For the long_lag fixed input, the two calendar rows are 2023-11-18 (360, 7 days from candidate 2023-11-16) and 2023-04-29 (26, far away). The median of the ±14d window would be 360 (single point). Using the single nearest observation gives the same value here but is more robust when the window captures multiple points from different seasonal phases across other origins.",
      "implementation_instructions": "Read task.json and history.csv. Compute gap_days. If gap_days <= 28: prediction = last_obs_val (persistence). If gap_days > 28: (1) cand1 = target_end_date - 364d; find the single observation with date closest to cand1 (min absolute day difference). Let v1 = its admissions value. (2) cand2 = target_end_date - 728d; find the single observation closest to cand2. If found and v2 > 0, compute ratio = v1 / v2; damped_ratio = 1.0 + 0.3 * (ratio - 1.0); prediction = v1 * damped_ratio. If cand2 not found or v2 == 0, prediction = v1. (3) If no observation within 60 days of cand1, fall back to median of all observations within ±28d of cand1; if still none, overall median. Clamp to max(0, prediction). Ensure finite.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"],
        "expected": "gap_days = 203 > 28 so long-lag branch is taken. cand1 = 2023-11-16; nearest prior-year observation is 2023-11-18 with value 360 (v1=360). The prediction should be 360.0 or a small damped adjustment thereof if a 728d anchor exists in the 83-row history."
      }
    }
  ]
}