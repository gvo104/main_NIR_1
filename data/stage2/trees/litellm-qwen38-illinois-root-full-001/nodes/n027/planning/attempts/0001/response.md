{
  "directions": [
    {
      "title": "Ratio-based seasonal scaling",
      "hypothesis": "The year-over-year intensity ratio estimated from recent observations (current value / same-calendar-week-last-year value) captures whether this season is running stronger or weaker than last year. Scaling the seasonal reference by this ratio produces a forecast that adapts to the relative intensity, outperforming a fixed-weight blend when the two seasons differ in pace. Expected benefit: reduced over-prediction during early onset when current values are well below last year's level at the same calendar position.",
      "rationale": "In the short_lag case, recent values (27, 34) are only ~50-63% of their year-ago counterparts (54), indicating this season is running below last year's pace. The parent's fixed 0.3 weight on the raw seasonal (102) over-anchors the forecast upward relative to the actual intensity ratio.",
      "implementation_instructions": "Read task.json and history.csv as in parent. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days > 28: use parent's annual analogue logic unchanged (closest to target-364 with ±7 then ±14, then same-month prior-year median, then overall median). If lag_days <= 28 and len(df) >= 2: (1) Compute trend_persistence exactly as parent (last 6 obs, polyfit degree 1, extrapolate to target, clamp >=0; blend 0.5*trend + 0.5*last_value). (2) Find seasonal_ref: closest obs to target_end_date - 364 within 14 days. (3) For each of the last 4 observations, find its seasonal counterpart: closest obs to (obs_date - 364 days) within 14 days. For each pair where counterpart_value > 0, compute ratio_i = obs_value / counterpart_value. (4) If at least 1 valid ratio exists: intensity = median(valid_ratios), clamp intensity to [0.2, 3.0]. seasonal_scaled = seasonal_ref * intensity (if seasonal_ref found and > 0, else seasonal_scaled = trend_persistence). forecast = 0.6 * trend_persistence + 0.4 * seasonal_scaled. (5) If no valid ratios (all denominators zero or no matches within 14 days): fall back to parent's short-lag blend (0.7 * trend_persistence + 0.3 * seasonal_ref if seasonal_ref > 0, else trend_persistence). (6) Clamp forecast to max(0, forecast). Fallback: if any step yields NaN or df is empty, output 0.0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"],
        "expected": "Two valid ratios computed (34/54≈0.63 and 27/54=0.5), median≈0.565, scaled seasonal≈57.6, final forecast in range [42, 52], below parent's ~58.25"
      }
    },
    {
      "title": "Adaptive seasonal weight by proximity",
      "hypothesis": "The informativeness of the seasonal reference depends on how close the current trajectory is to the seasonal level. When trend_persistence is far below the seasonal reference (early onset, ratio < 0.4), the seasonal is likely ahead of the current phase and should carry less weight. When they are close (ratio 0.7-1.3), the seasonal confirms the level and should carry more weight. This adaptive weighting reduces systematic bias in both early-onset and peak-exceeded scenarios compared to a fixed 0.3 weight.",
      "rationale": "In the short_lag case, trend_persistence (39.5) is only ~39% of the seasonal reference (102), indicating the season is still in early ramp-up. The parent's fixed 0.3 weight on the seasonal over-anchors the forecast upward by ~9 units relative to a weight of 0.15.",
      "implementation_instructions": "Read task.json and history.csv as in parent. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days > 28: use parent's annual analogue logic unchanged. If lag_days <= 28 and len(df) >= 2: (1) Compute trend_persistence exactly as parent (last 6 obs, polyfit degree 1, extrapolate, clamp; 0.5*trend + 0.5*last). (2) Find seasonal_ref: closest obs to target_end_date - 364 within 14 days. (3) If seasonal_ref found and > 0: compute r = trend_persistence / seasonal_ref. Set weight w based on r: if 0.7 <= r <= 1.3 then w=0.5; elif 0.4 <= r < 0.7 then w=0.3; elif r < 0.4 then w=0.15; elif 1.3 < r <= 2.0 then w=0.3; else (r > 2.0) w=0.15. forecast = (1-w) * trend_persistence + w * seasonal_ref. (4) If seasonal_ref not found or <= 0: forecast = trend_persistence. (5) Clamp to max(0, forecast). Fallback: if any step yields NaN or df is empty, output 0.0. No new inputs required beyond what the parent already reads.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"],
        "expected": "r = 39.5/102 ≈ 0.39 < 0.4, so w=0.15, forecast = 0.85*39.5 + 0.15*102 ≈ 48.9, below parent's 58.25"
      }
    }
  ]
}