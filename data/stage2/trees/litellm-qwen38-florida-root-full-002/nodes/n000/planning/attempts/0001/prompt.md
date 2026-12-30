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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}}
```

# Complete released history for short_lag
```csv
date,admissions
2022-10-01,78
2022-10-08,113
2022-10-15,101
2022-10-22,124
2022-10-29,241
2022-11-05,290
2022-11-12,453
2022-11-19,517
2022-11-26,743
2022-12-03,921
2022-12-10,789
2022-12-17,846
2022-12-24,1024
2022-12-31,1244
2023-01-07,1325
2023-01-14,702
2023-01-21,593
2023-01-28,423
2023-02-04,354
2023-02-11,300
2023-02-18,235
2023-02-25,215
2023-03-04,178
2023-03-11,179
2023-03-18,211
2023-03-25,158
2023-04-01,165
2023-04-08,185
2023-04-15,130
2023-04-22,152
2023-04-29,137
2023-05-06,128
2023-05-13,132
2023-05-20,140
2023-05-27,141
2023-06-03,148
2023-06-10,166
2023-06-17,148
2023-06-24,165
2023-07-01,158
2023-07-08,144
2023-07-15,138
2023-07-22,110
2023-07-29,132
2023-08-05,131
2023-08-12,133
2023-08-19,152
2023-08-26,160
2023-09-02,172
2023-09-09,150
2023-09-16,156
2023-09-23,172
2023-09-30,168
2023-10-07,227
2023-10-14,213
2023-10-21,291
2023-10-28,313
2023-11-04,443
2023-11-11,462
2023-11-18,652
2023-11-25,701
2023-12-02,743
2023-12-09,761
2023-12-16,843
2023-12-23,989
2023-12-30,1352
2024-01-06,1414
2024-01-13,1070
2024-01-20,908
2024-01-27,835
2024-02-03,711
2024-02-10,828
2024-02-17,678
2024-02-24,619
2024-03-02,538
2024-03-09,536
2024-03-16,516
2024-03-23,423
2024-03-30,404
2024-04-06,312
2024-04-13,326
2024-04-20,239
2024-04-27,262
2024-05-04,141
2024-05-11,85
2024-05-18,91
2024-05-25,97
2024-06-01,77
2024-06-08,81
2024-06-15,80
2024-06-22,64
2024-06-29,62
2024-07-06,56
2024-07-13,78
2024-07-20,59
2024-07-27,41
2024-08-03,54
2024-08-10,42
2024-08-17,45
2024-08-24,41
2024-08-31,38
2024-09-07,55
2024-09-14,79
2024-09-21,44
2024-09-28,46
2024-10-05,53
2024-10-12,17
2024-10-19,135
2024-10-26,113
2024-11-02,101
2024-11-09,347
```

# Complete released history for long_lag
```csv
date,admissions
2022-10-01,78
2022-10-08,113
2022-10-15,101
2022-10-22,124
2022-10-29,241
2022-11-05,290
2022-11-12,456
2022-11-19,518
2022-11-26,746
2022-12-03,921
2022-12-10,789
2022-12-17,844
2022-12-24,1024
2022-12-31,1213
2023-01-07,1297
2023-01-14,710
2023-01-21,593
2023-01-28,427
2023-02-04,356
2023-02-11,300
2023-02-18,236
2023-02-25,215
2023-03-04,178
2023-03-11,179
2023-03-18,211
2023-03-25,158
2023-04-01,165
2023-04-08,185
2023-04-15,130
2023-04-22,152
2023-04-29,137
2023-05-06,128
2023-05-13,132
2023-05-20,140
2023-05-27,141
2023-06-03,150
2023-06-10,166
2023-06-17,151
2023-06-24,165
2023-07-01,158
2023-07-08,144
2023-07-15,138
2023-07-22,110
2023-07-29,132
2023-08-05,135
2023-08-12,133
2023-08-19,152
2023-08-26,161
2023-09-02,172
2023-09-09,150
2023-09-16,156
2023-09-23,172
2023-09-30,178
2023-10-07,230
2023-10-14,215
2023-10-21,292
2023-10-28,313
2023-11-04,444
2023-11-11,462
2023-11-18,652
2023-11-25,701
2023-12-02,748
2023-12-09,763
2023-12-16,844
2023-12-23,989
2023-12-30,1336
2024-01-06,1416
2024-01-13,1071
2024-01-20,888
2024-01-27,836
2024-02-03,711
2024-02-10,828
2024-02-17,678
2024-02-24,625
2024-03-02,538
2024-03-09,536
2024-03-16,532
2024-03-23,428
2024-03-30,404
2024-04-06,314
2024-04-13,328
2024-04-20,243
2024-04-27,266
```
