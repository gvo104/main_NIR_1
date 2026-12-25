{
  "directions": [
    {
      "title": "Narrow robust long-lag seasonal median",
      "hypothesis": "Long-lag forecasts should rely on a compact prior-year seasonal window; taking the median of rows within ±14 days of the one-year analogue of target_end_date should reduce sensitivity to off-peak or anomalous weeks compared with the parent’s ±28-day mean, especially on the seven long-lag origins where the target is 161-203 days after the last observation.",
      "rationale": "The supplied ancestor path shows n007 (±14-day seasonal average) with MAE 516.046 and n017 (±28-day mean) with MAE 522.375, so the wider mean window is associated with a higher overall MAE and a narrower robust central tendency is a concrete repair to test.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort history by date. Let last_date and last_admissions be the final row and target_end_date be parsed from task. If (target_end_date-last_date).days <= 28, forecast=last_admissions. Otherwise analogue=target_end_date-pd.Timedelta(days=364). Select admissions where abs(date-analogue)<=14 days; if any, forecast=float(np.median(selected)). If none, select abs<=28 days and use median; if still none, use the median of the last four admissions when available, otherwise last_admissions. Set forecast=max(0.0, forecast) and if nonfinite replace with last_admissions. Write ./working/prediction.json with the key prediction.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18"
        ],
        "expected": "gap is 203 days, so the long-lag branch is taken; analogue=target_end_date-364=2023-11-18 and the row 2023-11-18 (360) is inside the ±14-day selection, so the selected set includes 360 and the written forecast is finite and nonnegative."
      }
    },
    {
      "title": "Blended prior-year ratio for short-lag",
      "hypothesis": "At the 14-day short-lag horizon, the prior-year seasonal change from the week corresponding to the last observation to the week corresponding to target_end_date is a plausible signal; scaling the prior-year target by the current/prior-year same-date ratio and blending 50/50 with persistence should improve forecasts when the target is in an active seasonal phase while avoiding large errors when the current season differs.",
      "rationale": "The fixed short_lag case provides last observation 2024-11-09=142 and prior-year rows 2023-11-11=231 and 2023-11-25=459, a 14-day seasonal ramp available at forecast time that the parent’s last-observation rule discards.",
      "implementation_instructions": "Read ./input/history.csv and ./input/task.json. If gap to target_end_date <=28 days: target_analogue=target_end_date-364d, ref_analogue=last_date-364d. For each analogue select the history row with the smallest abs(date-analogue), tie earliest, and accept only if that distance <=7d. If both accepted and ref_admissions >=5 and 0.25 <= last_admissions/ref_admissions <=4.0, seasonal=target_admissions*last_admissions/ref_admissions and forecast=0.5*last_admissions+0.5*seasonal; otherwise forecast=last_admissions. If gap>28, keep the parent long-lag rule: mean of rows within ±28d of target_end_date-364d, else median of last four, else last. Clip to nonnegative; if nonfinite use last_admissions. Write ./working/prediction.json with the key prediction.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "gap 14 takes the short-lag branch; exact analogues 2023-11-11 (231) and 2023-11-25 (459) are found, so forecast=0.5*142+0.5*459*(142/231), about 212.1, finite and nonnegative."
      }
    }
  ]
}