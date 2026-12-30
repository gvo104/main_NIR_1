{
  "directions": [
    {
      "title": "Short-lag persistence",
      "hypothesis": "When the target is only 14-28 days ahead, week-to-week persistence is the strongest available signal; predicting with the last published admission value instead of a 70/30 two-week blend should reduce MAE on the 28 short-lag validation origins.",
      "rationale": "Ancestor n000 persistence baseline (MAE 407.74) and n004 lag-adaptive persistence (416.54) both outperform the parent (466.11), while seasonal-only n001 is much worse (667.29); this supports recent persistence over the parent's 0.7/0.3 blend for the dominant short-lag origins.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and create ./working if needed. If the history is empty, write 0.0. Let last_date and last be the final row and n be the row count. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28, set prediction = last; if n == 1, prediction = last. If gap_days > 28, preserve the parent long-lag behavior: prediction = mean of the last min(8, n) admissions, with n >= 1 in that branch so the denominator is nonzero. Clamp prediction to at least 0.0 and write the prediction key as a finite number to ./working/prediction.json.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2024-11-02"
        ],
        "expected": "For short_lag, last_date 2024-11-09 has gap 14 to 2024-11-23, so the short-lag branch is taken and prediction is 347.0, the admissions value on 2024-11-09, not the parent 0.7*347 + 0.3*101 blend."
      }
    },
    {
      "title": "Long-lag latest-level persistence",
      "hypothesis": "For targets more than 28 days ahead, an 8-week trailing mean mixes older weeks and can dilute the most current level; using the latest observation as the long-lag persistence estimate should reduce MAE on the 7 long-lag origins when the recent level is closer than the smoothed 8-week mean.",
      "rationale": "Ancestor n000 latest-observation persistence (407.74) outperforms the parent's 8-week long-lag mean (466.11), and the released long_lag recent series moves from 428 to 266, so an 8-week mean can overstate the latest level; this makes a shorter persistence window a supported refinement.",
      "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and create ./working if needed. If the history is empty, write 0.0. Let last_date and last be the final row and n be the row count. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28, preserve the parent short-lag behavior: prediction = 0.7*last + 0.3*second_last, or last if n == 1. If gap_days > 28, set prediction = last instead of the parent mean of the last min(8, n) admissions. Clamp prediction to at least 0.0 and write the prediction key as a finite number to ./working/prediction.json. The modified branch has no denominator; the preserved short branch uses only existing rows.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2024-04-20"
        ],
        "expected": "For long_lag, last_date 2024-04-27 has gap 203 to 2024-11-16, so the modified long-lag branch is taken and prediction is 266.0, the admissions value on 2024-04-27, not the parent trailing 8-week mean."
      }
    }
  ]
}