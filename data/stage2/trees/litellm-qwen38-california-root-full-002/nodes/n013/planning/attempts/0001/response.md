{
  "directions": [
    {
      "title": "Recent-level seasonal blend for short-lag",
      "hypothesis": "At the 14-day lead time present on 28 validation origins, current admissions are a strong persistence signal, as indicated by ancestor n000's MAE of 525.77 versus the parent's 932.59. The parent's short branch discards this by using only the 52-week analogue. Blending a recent persistence estimate with the 52-week seasonal anchor should reduce MAE when the current season is milder or stronger than last year, especially at short lead times.",
      "rationale": "The short_lag case contains latest released observation 2024-11-09 with admissions 142, while the parent's 52-week anchor row 2023-11-25 has admissions 459, showing a current-season level far from the parent's sole short-branch estimate.",
      "implementation_instructions": "Load task.json and history.csv; parse dates; sort by date; keep only rows with date <= issue_date. If history is empty, write prediction 0. Compute latest_date as the last history date and gap = (target_end_date - latest_date).days. If gap <= 60: let P be the admissions value at latest_date. Let S be the parent 52-week seasonal estimate: nearest row to target_end_date - 364 days within 14 days; if none, median of rows in the analogue ISO year and ISO week; if none, median of rows from Nov 1 through Jan 31 in the analogue calendar year; if none, overall median. If S is missing or nonfinite, use P; if P is missing or nonfinite, use S. Forecast = 0.7*P + 0.3*S. If gap > 60, retain the parent stale branch unchanged. Finally clip to >=0 and replace nonfinite values with 0. Required inputs are the released history and task dates only. Fallbacks cover empty history, missing seasonal anchor, missing recent value, and nonfinite arithmetic.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-25"
        ],
        "expected": "gap=14 selects the short-lag blend; P=142 from 2024-11-09, S=459 from 2023-11-25, so prediction = 0.7*142 + 0.3*459 = 237.1."
      }
    },
    {
      "title": "Season-gated stale-season scale",
      "hypothesis": "For the 161-203 day lead times, the multi-year same-week median captures target-season phase, but the parent's current-season scale can be computed from out-of-season spring rows and small denominators. Using a scale only when an available current-season row is paired with its 52-week prior row, otherwise scale=1.0, should remove spurious inflation or deflation on long-lag origins while preserving the intended seasonal median.",
      "rationale": "In long_lag, target_end_date is 2024-11-16, latest released row is 2024-04-27 with admissions 151, and the parent's backward scan would pair it with 2023-04-29 with admissions 26, producing a clipped 1.5 multiplier even though no 2024 November observation is available.",
      "implementation_instructions": "Keep the parent interface and filter history to date <= issue_date. If gap <= 60, use the parent short branch unchanged. If gap > 60: build the parent multi-year candidate set from anchors target_end_date - 364*k days within 7 days while anchor >= first history date; base = median(candidates), or fall back to the parent 52-week logic if none exist. For scale, define the target in-season window as the four consecutive calendar months beginning one month before target month, wrapping December to January, so November includes October through January. Scan history from latest backward and consider only dates d whose month is in that window. For each such d, find the nearest row to d - 364 days within 14 days, breaking ties by earlier date; if prior_admissions > 0, set ratio = clip(d_admissions / prior_admissions, 0.5, 1.5) and stop; skip prior_admissions <= 0. If no valid in-season pair is found, scale = 1.0. Forecast = max(0, base * scale), replacing nonfinite values with 0. Required inputs are the released history and task dates. Zero denominators are skipped, and missing in-season pairs fall back to scale 1.0.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "gap=203 selects the stale branch; 2023-11-18=360 is the 52-week seasonal candidate, while 2024-04-27/2023-04-29 is out-of-season, so scale=1.0 and the forecast is the un-scaled seasonal median."
      }
    }
  ]
}