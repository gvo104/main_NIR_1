{
  "directions": [
    {
      "title": "Most-Recent Seasonal Ratio Short Lag",
      "hypothesis": "At 14-day horizons, the latest observed level scaled by last year's two-week seasonal step carries the current epidemic scale. Using the most recent year-over-year ratio instead of a 4-week median should reduce delayed-response bias and lower MAE on the 28 short-lag origins.",
      "rationale": "n032's 4-week median short-lag change raised aggregate MAE from 345.23 at n015 to 434.91, while 28 of 35 validation origins have a 14-day lag from last observation to target.",
      "implementation_instructions": "Modify only the gap_days <= 21 branch. Read task.json target_end_date and history.csv, sort by date. Let last_date be the final date and level be the final admissions if positive, otherwise the mean of the last three admissions (0 if none). Find seasonal_target as the nearest admissions to target_end_date - 364 days within 14 days, and seasonal_last as the nearest admissions to last_date - 364 days within 14 days, with ties resolved by earliest date. If both are found and seasonal_last > 0, forecast = level * seasonal_target / seasonal_last. Otherwise, if level > 0, forecast = level; else if seasonal_target is found, forecast = seasonal_target; else forecast = 0. Leave medium and long branches unchanged. Clip forecast to nonnegative and replace nonfinite values with 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap_days=14 selects the short-lag branch; seasonal_target=178 at 2023-11-25, seasonal_last=88 at 2023-11-11, level=55 from 2024-11-09, so forecast=55*178/88≈111.61."
      }
    },
    {
      "title": "Most-Recent Long-Lag Seasonal Analogue",
      "hypothesis": "At 161-203 day horizons, the closest same-week seasonal analogue from the most recent prior year is the most informative seasonal signal. Using the first found analogue in order 364, 728, 1092 should reduce drift from older seasons and lower MAE on the seven long-lag origins.",
      "rationale": "n015's equal-weight multi-year long-lag average increased MAE from 334.04 to 345.23, and the long_lag case has a 203-day gap with a released 364-day analogue 2023-11-18=123.",
      "implementation_instructions": "Modify only the gap_days > 60 branch. For target_end_date, examine offsets 364, 728, and 1092 days earlier in that order. For each offset, find the nearest history observation within 14 days, with ties resolved by earliest date. Use the first found value as the forecast. If no seasonal analogue is found, forecast is the mean of the last min(3, len(history)) admissions, or 0 if history is empty. Preserve the short and medium branches from the parent. Clip to nonnegative and replace nonfinite values with 0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap_days=203 selects the long-lag branch; the 364-day analogue date 2023-11-18 is found with admissions 123, so the first-found analogue rule gives forecast=123."
      }
    }
  ]
}