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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Complete released history for short_lag
```csv
date,admissions
2022-10-01,10
2022-10-08,12
2022-10-15,28
2022-10-22,39
2022-10-29,106
2022-11-05,155
2022-11-12,256
2022-11-19,386
2022-11-26,801
2022-12-03,1102
2022-12-10,956
2022-12-17,733
2022-12-24,578
2022-12-31,555
2023-01-07,433
2023-01-14,173
2023-01-21,68
2023-01-28,73
2023-02-04,28
2023-02-11,31
2023-02-18,28
2023-02-25,31
2023-03-04,24
2023-03-11,16
2023-03-18,12
2023-03-25,30
2023-04-01,37
2023-04-08,25
2023-04-15,37
2023-04-22,25
2023-04-29,19
2023-05-06,24
2023-05-13,30
2023-05-20,25
2023-05-27,37
2023-06-03,22
2023-06-10,21
2023-06-17,20
2023-06-24,13
2023-07-01,8
2023-07-08,11
2023-07-15,10
2023-07-22,12
2023-07-29,10
2023-08-05,12
2023-08-12,13
2023-08-19,9
2023-08-26,12
2023-09-02,9
2023-09-09,15
2023-09-16,18
2023-09-23,20
2023-09-30,18
2023-10-07,21
2023-10-14,18
2023-10-21,27
2023-10-28,21
2023-11-04,34
2023-11-11,54
2023-11-18,71
2023-11-25,102
2023-12-02,165
2023-12-09,205
2023-12-16,253
2023-12-23,464
2023-12-30,576
2024-01-06,511
2024-01-13,380
2024-01-20,335
2024-01-27,275
2024-02-03,272
2024-02-10,250
2024-02-17,262
2024-02-24,318
2024-03-02,331
2024-03-09,267
2024-03-16,250
2024-03-23,212
2024-03-30,201
2024-04-06,182
2024-04-13,186
2024-04-20,122
2024-04-27,88
2024-05-04,43
2024-05-11,13
2024-05-18,10
2024-05-25,9
2024-06-01,9
2024-06-08,8
2024-06-15,9
2024-06-22,6
2024-06-29,6
2024-07-06,8
2024-07-13,5
2024-07-20,4
2024-07-27,3
2024-08-03,4
2024-08-10,6
2024-08-17,1
2024-08-24,3
2024-08-31,3
2024-09-07,1
2024-09-14,6
2024-09-21,7
2024-09-28,4
2024-10-05,2
2024-10-12,1
2024-10-19,5
2024-10-26,12
2024-11-02,27
2024-11-09,34
```

# Complete released history for long_lag
```csv
date,admissions
2022-10-01,10
2022-10-08,12
2022-10-15,28
2022-10-22,39
2022-10-29,106
2022-11-05,161
2022-11-12,268
2022-11-19,400
2022-11-26,861
2022-12-03,1146
2022-12-10,984
2022-12-17,738
2022-12-24,579
2022-12-31,559
2023-01-07,433
2023-01-14,173
2023-01-21,69
2023-01-28,73
2023-02-04,28
2023-02-11,31
2023-02-18,28
2023-02-25,31
2023-03-04,24
2023-03-11,16
2023-03-18,12
2023-03-25,30
2023-04-01,28
2023-04-08,25
2023-04-15,37
2023-04-22,25
2023-04-29,19
2023-05-06,24
2023-05-13,30
2023-05-20,25
2023-05-27,28
2023-06-03,22
2023-06-10,21
2023-06-17,21
2023-06-24,13
2023-07-01,8
2023-07-08,11
2023-07-15,10
2023-07-22,12
2023-07-29,10
2023-08-05,12
2023-08-12,13
2023-08-19,9
2023-08-26,12
2023-09-02,9
2023-09-09,15
2023-09-16,18
2023-09-23,20
2023-09-30,18
2023-10-07,21
2023-10-14,18
2023-10-21,27
2023-10-28,21
2023-11-04,34
2023-11-11,54
2023-11-18,72
2023-11-25,102
2023-12-02,165
2023-12-09,205
2023-12-16,254
2023-12-23,464
2023-12-30,577
2024-01-06,511
2024-01-13,380
2024-01-20,335
2024-01-27,275
2024-02-03,272
2024-02-10,250
2024-02-17,262
2024-02-24,299
2024-03-02,331
2024-03-09,269
2024-03-16,258
2024-03-23,216
2024-03-30,204
2024-04-06,182
2024-04-13,186
2024-04-20,122
2024-04-27,86
```
