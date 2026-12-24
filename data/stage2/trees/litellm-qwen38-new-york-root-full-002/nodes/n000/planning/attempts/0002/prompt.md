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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Complete released history for short_lag
```csv
date,admissions
2022-10-01,28
2022-10-08,38
2022-10-15,48
2022-10-22,43
2022-10-29,106
2022-11-05,190
2022-11-12,278
2022-11-19,495
2022-11-26,789
2022-12-03,1325
2022-12-10,1496
2022-12-17,1733
2022-12-24,1517
2022-12-31,1309
2023-01-07,956
2023-01-14,517
2023-01-21,309
2023-01-28,236
2023-02-04,145
2023-02-11,104
2023-02-18,87
2023-02-25,55
2023-03-04,49
2023-03-11,56
2023-03-18,67
2023-03-25,106
2023-04-01,75
2023-04-08,78
2023-04-15,75
2023-04-22,47
2023-04-29,37
2023-05-06,52
2023-05-13,54
2023-05-20,50
2023-05-27,61
2023-06-03,46
2023-06-10,39
2023-06-17,37
2023-06-24,36
2023-07-01,29
2023-07-08,23
2023-07-15,17
2023-07-22,28
2023-07-29,19
2023-08-05,33
2023-08-12,21
2023-08-19,15
2023-08-26,20
2023-09-02,38
2023-09-09,21
2023-09-16,12
2023-09-23,19
2023-09-30,48
2023-10-07,37
2023-10-14,26
2023-10-21,37
2023-10-28,48
2023-11-04,57
2023-11-11,88
2023-11-18,123
2023-11-25,178
2023-12-02,345
2023-12-09,509
2023-12-16,744
2023-12-23,944
2023-12-30,1343
2024-01-06,1278
2024-01-13,1037
2024-01-20,862
2024-01-27,923
2024-02-03,769
2024-02-10,768
2024-02-17,789
2024-02-24,793
2024-03-02,773
2024-03-09,596
2024-03-16,414
2024-03-23,356
2024-03-30,391
2024-04-06,411
2024-04-13,366
2024-04-20,217
2024-04-27,164
2024-05-04,132
2024-05-11,52
2024-05-18,28
2024-05-25,20
2024-06-01,12
2024-06-08,10
2024-06-15,10
2024-06-22,7
2024-06-29,6
2024-07-06,4
2024-07-13,1
2024-07-20,14
2024-07-27,1
2024-08-03,0
2024-08-10,3
2024-08-17,1
2024-08-24,2
2024-08-31,0
2024-09-07,0
2024-09-14,2
2024-09-21,3
2024-09-28,5
2024-10-05,7
2024-10-12,0
2024-10-19,5
2024-10-26,7
2024-11-02,15
2024-11-09,55
```

# Complete released history for long_lag
```csv
date,admissions
2022-10-01,28
2022-10-08,38
2022-10-15,48
2022-10-22,43
2022-10-29,106
2022-11-05,190
2022-11-12,278
2022-11-19,496
2022-11-26,789
2022-12-03,1326
2022-12-10,1498
2022-12-17,1719
2022-12-24,1526
2022-12-31,1309
2023-01-07,949
2023-01-14,517
2023-01-21,309
2023-01-28,211
2023-02-04,145
2023-02-11,104
2023-02-18,87
2023-02-25,55
2023-03-04,49
2023-03-11,56
2023-03-18,67
2023-03-25,72
2023-04-01,75
2023-04-08,78
2023-04-15,75
2023-04-22,47
2023-04-29,37
2023-05-06,52
2023-05-13,54
2023-05-20,50
2023-05-27,61
2023-06-03,37
2023-06-10,39
2023-06-17,37
2023-06-24,36
2023-07-01,29
2023-07-08,23
2023-07-15,17
2023-07-22,28
2023-07-29,19
2023-08-05,33
2023-08-12,21
2023-08-19,15
2023-08-26,20
2023-09-02,38
2023-09-09,21
2023-09-16,12
2023-09-23,19
2023-09-30,48
2023-10-07,37
2023-10-14,26
2023-10-21,37
2023-10-28,48
2023-11-04,57
2023-11-11,88
2023-11-18,123
2023-11-25,178
2023-12-02,345
2023-12-09,509
2023-12-16,744
2023-12-23,935
2023-12-30,1343
2024-01-06,1278
2024-01-13,1028
2024-01-20,863
2024-01-27,923
2024-02-03,770
2024-02-10,703
2024-02-17,790
2024-02-24,798
2024-03-02,773
2024-03-09,596
2024-03-16,414
2024-03-23,357
2024-03-30,392
2024-04-06,411
2024-04-13,366
2024-04-20,217
2024-04-27,163
```
