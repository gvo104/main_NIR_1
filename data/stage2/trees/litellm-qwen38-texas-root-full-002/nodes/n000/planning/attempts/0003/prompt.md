# Planning contract

Analyze the released histories for the forecasting task and select K initial modelling experiments.

1. In data_analysis, summarize which patterns are visible in the released histories, how the short and long observation lags change the useful evidence, and which of your assumptions still need testing. Separate observed facts from hypotheses. The two histories represent different issue dates. Use each as an independent example of what a program would receive at that issue date.
2. Compare candidate forecasting mechanisms before selecting K simple, independently implementable models from different families. For each, identify its primary signal, its assumptions, and the lag regime where it is plausible. Two variants of the same annual analogue or blends of that analogue with the latest level count as one family. Use the released evidence to choose the families. Each model should be a useful starting point for its own branch.
3. Use calendar dates to align the forecast with target_end_date. Give the essential formula or fitting steps, minimum data and a fallback for missing prerequisites. If the method learns from historical examples, explain how training reproduces the forecast horizon and information availability, including any assumption needed to approximate historical release dates.
4. For each direction, give one check that reaches its main mechanism. Choose short_lag or long_lag and cite one to three distinct dates shown in that case's recent_rows or calendar_rows. State a verifiable forecast, branch or invariant. Use the observed values and check the arithmetic against the proposed formula. Describe the response to the other lag regime in the implementation instructions.

Return one JSON object with exactly two keys: data_analysis, a nonempty string of at most 1000 characters, and directions, an array of exactly K objects. Use this structure for each direction:

```json
{
  "title": "<short model name>",
  "hypothesis": "<primary signal, expected effect and when>",
  "rationale": "<one observation from the released histories>",
  "implementation_instructions": "<formula or fit steps, calendar alignment, applicability and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from recent_rows or calendar_rows>"],
    "expected": "<short verifiable result, branch or invariant>"
  }
}
```

Keep the analysis and directions concise. Titles have a 120-character limit, check expectations a 400-character limit and the other direction fields a 3000-character limit. Output the finished JSON directly and end after its closing brace.

K = 3

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}}
```

# Complete released history for short_lag
```csv
date,admissions
2022-10-01,127
2022-10-08,223
2022-10-15,308
2022-10-22,479
2022-10-29,706
2022-11-05,961
2022-11-12,1108
2022-11-19,1168
2022-11-26,1798
2022-12-03,2182
2022-12-10,1775
2022-12-17,1533
2022-12-24,1302
2022-12-31,1413
2023-01-07,1246
2023-01-14,764
2023-01-21,491
2023-01-28,347
2023-02-04,281
2023-02-11,270
2023-02-18,241
2023-02-25,208
2023-03-04,171
2023-03-11,157
2023-03-18,159
2023-03-25,131
2023-04-01,156
2023-04-08,128
2023-04-15,126
2023-04-22,102
2023-04-29,110
2023-05-06,197
2023-05-13,99
2023-05-20,97
2023-05-27,106
2023-06-03,83
2023-06-10,75
2023-06-17,100
2023-06-24,109
2023-07-01,87
2023-07-08,79
2023-07-15,96
2023-07-22,86
2023-07-29,92
2023-08-05,109
2023-08-12,119
2023-08-19,122
2023-08-26,110
2023-09-02,126
2023-09-09,110
2023-09-16,128
2023-09-23,102
2023-09-30,118
2023-10-07,121
2023-10-14,168
2023-10-21,242
2023-10-28,245
2023-11-04,348
2023-11-11,427
2023-11-18,428
2023-11-25,534
2023-12-02,699
2023-12-09,829
2023-12-16,1155
2023-12-23,1597
2023-12-30,1975
2024-01-06,2093
2024-01-13,1964
2024-01-20,1682
2024-01-27,1868
2024-02-03,1869
2024-02-10,1500
2024-02-17,1125
2024-02-24,995
2024-03-02,811
2024-03-09,637
2024-03-16,538
2024-03-23,398
2024-03-30,360
2024-04-06,308
2024-04-13,275
2024-04-20,255
2024-04-27,171
2024-05-04,89
2024-05-11,1
2024-05-18,0
2024-05-25,3
2024-06-01,0
2024-06-08,1
2024-06-15,1
2024-06-22,1
2024-06-29,0
2024-07-06,3
2024-07-13,1
2024-07-20,5
2024-07-27,0
2024-08-03,2
2024-08-10,3
2024-08-17,4
2024-08-24,2
2024-08-31,5
2024-09-07,1
2024-09-14,1
2024-09-21,1
2024-09-28,1
2024-10-05,2
2024-10-12,79
2024-10-19,46
2024-10-26,63
2024-11-02,95
2024-11-09,182
```

# Complete released history for long_lag
```csv
date,admissions
2022-10-01,129
2022-10-08,225
2022-10-15,311
2022-10-22,481
2022-10-29,708
2022-11-05,968
2022-11-12,1117
2022-11-19,1178
2022-11-26,1802
2022-12-03,2213
2022-12-10,1796
2022-12-17,1524
2022-12-24,1248
2022-12-31,1380
2023-01-07,1251
2023-01-14,772
2023-01-21,495
2023-01-28,348
2023-02-04,261
2023-02-11,272
2023-02-18,245
2023-02-25,208
2023-03-04,160
2023-03-11,157
2023-03-18,161
2023-03-25,131
2023-04-01,143
2023-04-08,128
2023-04-15,114
2023-04-22,102
2023-04-29,110
2023-05-06,111
2023-05-13,100
2023-05-20,97
2023-05-27,79
2023-06-03,83
2023-06-10,75
2023-06-17,93
2023-06-24,109
2023-07-01,87
2023-07-08,79
2023-07-15,96
2023-07-22,86
2023-07-29,79
2023-08-05,95
2023-08-12,119
2023-08-19,124
2023-08-26,103
2023-09-02,126
2023-09-09,110
2023-09-16,128
2023-09-23,127
2023-09-30,123
2023-10-07,112
2023-10-14,168
2023-10-21,242
2023-10-28,246
2023-11-04,305
2023-11-11,373
2023-11-18,373
2023-11-25,467
2023-12-02,546
2023-12-09,590
2023-12-16,910
2023-12-23,1259
2023-12-30,1530
2024-01-06,1589
2024-01-13,1391
2024-01-20,1292
2024-01-27,1435
2024-02-03,1350
2024-02-10,1176
2024-02-17,892
2024-02-24,788
2024-03-02,655
2024-03-09,487
2024-03-16,462
2024-03-23,339
2024-03-30,301
2024-04-06,247
2024-04-13,208
2024-04-20,190
2024-04-27,150
```

# Planning diagnostic
{"message": "check requires one to three observation dates", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
