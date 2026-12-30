{
  "directions": [
    {
      "title": "Multiplicative seasonal analogue",
      "hypothesis": "A stable current-to-prior-year level ratio is more plausible than a constant weekly difference in flu upswings; multiplying the last observation by the prior-year target/recent week ratio should reduce MAE when both prior-year anchors exist and the current level is positive.",
      "rationale": "Ancestor n003, a prior-year seasonal analogue scaled by the latest current level relative to the prior-year corresponding week, had MAE 360.65, while the additive parent has 490.25; the aggregate gap supports multiplicative seasonality over additive differencing.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort ascending, and keep only date <= issue_date. If empty, write 0. Let last_date and latest be the last row. Try offsets 365, 364, and 366 and find the nearest row within 7 days for target_end_date-offset (target_anchor) and last_date-offset (recent_anchor). If both anchors exist and recent_anchor_value > 0: if latest > 0 and target_anchor_value > 0, prediction = latest * target_anchor_value / recent_anchor_value; else if target_anchor_value > 0, prediction = target_anchor_value; else prediction = latest. Otherwise, if target_anchor exists with value > 0, use target_anchor_value when latest == 0, otherwise use latest; if that does not apply, use latest if present, otherwise median admissions. Clip to 0. Deterministic O(n), no future rows.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25",
          "2023-11-11"
        ],
        "expected": "multiplicative branch active: prediction = 182*534/427 (about 227.6), finite nonnegative, using 2024-11-09=182, 2023-11-25=534, and 2023-11-11=427."
      }
    },
    {
      "title": "Multi-point current-to-prior-year scale transfer",
      "hypothesis": "The current season's intensity can be estimated more robustly from several recent contemporaneous current/prior-year pairs than from the last week alone; applying the median scale to the prior-year target should reduce single-week noise and use information the parent discards.",
      "rationale": "The fixed long_lag case supplies six current spring rows, including 2024-04-27=150, plus prior-year anchors 2023-04-29=110 and 2023-11-18=373, so multiple aligned current/prior-year scales are available for a 203-day forecast.",
      "implementation_instructions": "Read task.json and history.csv; keep date <= issue_date; if empty write 0. Let latest be the last admission. Find target_anchor as the nearest row within 7 days to target_end_date minus 365, trying 364/366 if needed. For each of the last up to 4 rows, find the prior-year row nearest date minus 365 (try 364/366) within 7 days. For each pair with prior value > 0, compute current/prior; let scale be the median of valid ratios, or 1 if none. If target_anchor exists and target_anchor_value > 0: prediction = target_anchor_value * scale; if prediction == 0 and latest > 0, set prediction = latest. If target_anchor is missing or nonpositive: prediction = latest if latest > 0 else 0. If scale is nonfinite, set scale = 1 before use. Clip to 0. Zero prior-year denominators are excluded. Deterministic O(n).",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-04-29",
          "2023-11-18"
        ],
        "expected": "scale-transfer branch active: the pair 2024-04-27=150 and 2023-04-29=110 is included in the median scale, target_anchor 2023-11-18=373 is used, and the output is finite nonnegative."
      }
    }
  ]
}