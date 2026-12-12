{
  "directions": [
    {
      "title": "Short-lag shrunken seasonal-ratio blend",
      "hypothesis": "For short-lag origins, the latest value captures current level but ignores prior-year seasonal scale. The ratio of the latest value to the prior-year same-week value estimates current-season strength; applying a quarter-sized shrinkage to that ratio and using only a quarter weight on the adjusted prior-year target should reduce MAE when persistence is biased by seasonal ramp, while limiting variance relative to full ratio scaling. Expected effect is strongest in late-fall weeks where both anchors exist.",
      "rationale": "In short_lag, the last row 2024-11-09 has 142 admissions, the prior same-week row 2023-11-11 has 231, and the prior-year target row 2023-11-25 has 459; the parent short-lag persistence uses only 142 and discards both calendar anchors.",
      "implementation_instructions": "Modify only the parent short-lag branch (lag_days <= 28). Read task.json and history.csv as in the parent. Let L be the last observed admissions. If history is empty, write 0. Compute P as the admissions value of the history row closest to target_end_date - 364 days within 7 calendar days; if ties choose the earlier date. Compute S as the admissions value of the history row closest to last_date - 364 days within 7 days; if ties choose the earlier date. If P is missing, prediction = L. Else if S is missing or S <= 0, prediction = 0.75*L + 0.25*P. Else r = L / S, clip r to [0.25, 4.0], r_s = 1 + 0.25*(r - 1), seasonal = P * r_s, and prediction = 0.75*L + 0.25*seasonal. For lag_days > 28 keep the parent long-lag branch unchanged. Clip to finite nonnegative. Fallbacks: empty history 0; missing P persistence; zero denominator S <= 0 sets r_s=1 and uses the P blend; nonfinite outputs 0.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "lag_days=14, r=142/231=0.6147, r_s=0.9037, seasonal=459*0.9037=414.8, prediction=0.75*142+0.25*414.8=210.2, not the parent 142."
      }
    },
    {
      "title": "Long-lag multi-year same-week seasonal median",
      "hypothesis": "For long-lag origins, a single nearest prior-year same-week value can be an atypical seasonal peak. Using the median of all available same-week observations across prior years at the target calendar date should provide a more stable seasonal level and reduce MAE when one year is unusual; effect is strongest when at least two prior-year same-week rows are available in the released history.",
      "rationale": "In long_lag, target_end_date 2024-11-16 has a released prior-year same-week row 2023-11-18 with 360 admissions, while the last April row is 2024-04-27 with 151; the parent long-lag branch uses only the nearest prior-year value and does not median multiple prior years if present.",
      "implementation_instructions": "Modify only the parent long-lag branch (lag_days > 28), keeping short-lag persistence unchanged. For lag_days > 28, build a candidate set: for k=1,2,... while target_end_date - 364*k is not earlier than the first history date, find the history row closest to that candidate date within 7 days and include its admissions if found; use earlier date for ties. If the candidate set is nonempty, prediction = median(candidate admissions), averaging the two middle values for an even count. If empty, fall back to the parent seasonal rule: nearest prior-year target within 7 days; if that is missing, use median of all admissions; if history is empty, 0. Clip to finite nonnegative. No division is used, so zero denominators are not applicable, but all missing-anchor paths return finite values.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2023-11-18",
          "2024-04-27"
        ],
        "expected": "lag_days=203 > 28 and 2023-11-18=360 is within 7 days of target-364, so the multi-year seasonal median branch is selected and includes 360; the last April value 151 is not used as the seasonal forecast."
      }
    }
  ]
}