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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Complete released history for short_lag
```csv
date,admissions
2022-10-01,68
2022-10-08,92
2022-10-15,87
2022-10-22,121
2022-10-29,199
2022-11-05,416
2022-11-12,858
2022-11-19,1499
2022-11-26,2631
2022-12-03,3159
2022-12-10,2435
2022-12-17,1614
2022-12-24,1596
2022-12-31,1423
2023-01-07,913
2023-01-14,411
2023-01-21,208
2023-01-28,126
2023-02-04,115
2023-02-11,93
2023-02-18,73
2023-02-25,79
2023-03-04,62
2023-03-11,47
2023-03-18,60
2023-03-25,36
2023-04-01,29
2023-04-08,45
2023-04-15,33
2023-04-22,37
2023-04-29,26
2023-05-06,22
2023-05-13,33
2023-05-20,24
2023-05-27,23
2023-06-03,48
2023-06-10,43
2023-06-17,36
2023-06-24,27
2023-07-01,49
2023-07-08,26
2023-07-15,54
2023-07-22,39
2023-07-29,37
2023-08-05,43
2023-08-12,35
2023-08-19,31
2023-08-26,29
2023-09-02,38
2023-09-09,42
2023-09-16,41
2023-09-23,46
2023-09-30,46
2023-10-07,45
2023-10-14,60
2023-10-21,50
2023-10-28,76
2023-11-04,97
2023-11-11,231
2023-11-18,372
2023-11-25,459
2023-12-02,683
2023-12-09,868
2023-12-16,1077
2023-12-23,1763
2023-12-30,1810
2024-01-06,1470
2024-01-13,1075
2024-01-20,1096
2024-01-27,732
2024-02-03,547
2024-02-10,464
2024-02-17,342
2024-02-24,302
2024-03-02,266
2024-03-09,207
2024-03-16,188
2024-03-23,175
2024-03-30,180
2024-04-06,151
2024-04-13,179
2024-04-20,157
2024-04-27,156
2024-05-04,77
2024-05-11,49
2024-05-18,57
2024-05-25,42
2024-06-01,56
2024-06-08,59
2024-06-15,58
2024-06-22,64
2024-06-29,49
2024-07-06,37
2024-07-13,39
2024-07-20,35
2024-07-27,29
2024-08-03,31
2024-08-10,19
2024-08-17,32
2024-08-24,18
2024-08-31,20
2024-09-07,15
2024-09-14,25
2024-09-21,17
2024-09-28,26
2024-10-05,30
2024-10-12,30
2024-10-19,70
2024-10-26,130
2024-11-02,89
2024-11-09,142
```

# Complete released history for long_lag
```csv
date,admissions
2022-10-01,68
2022-10-08,92
2022-10-15,87
2022-10-22,121
2022-10-29,199
2022-11-05,416
2022-11-12,858
2022-11-19,1499
2022-11-26,2631
2022-12-03,3160
2022-12-10,2406
2022-12-17,1635
2022-12-24,1600
2022-12-31,1420
2023-01-07,916
2023-01-14,412
2023-01-21,208
2023-01-28,127
2023-02-04,115
2023-02-11,93
2023-02-18,73
2023-02-25,79
2023-03-04,62
2023-03-11,47
2023-03-18,60
2023-03-25,36
2023-04-01,29
2023-04-08,45
2023-04-15,34
2023-04-22,37
2023-04-29,26
2023-05-06,22
2023-05-13,35
2023-05-20,25
2023-05-27,26
2023-06-03,49
2023-06-10,43
2023-06-17,36
2023-06-24,27
2023-07-01,49
2023-07-08,26
2023-07-15,53
2023-07-22,30
2023-07-29,37
2023-08-05,43
2023-08-12,35
2023-08-19,31
2023-08-26,29
2023-09-02,38
2023-09-09,42
2023-09-16,41
2023-09-23,51
2023-09-30,47
2023-10-07,45
2023-10-14,61
2023-10-21,51
2023-10-28,76
2023-11-04,97
2023-11-11,222
2023-11-18,360
2023-11-25,437
2023-12-02,631
2023-12-09,807
2023-12-16,996
2023-12-23,1632
2023-12-30,1752
2024-01-06,1420
2024-01-13,1030
2024-01-20,1042
2024-01-27,706
2024-02-03,517
2024-02-10,411
2024-02-17,328
2024-02-24,300
2024-03-02,269
2024-03-09,207
2024-03-16,189
2024-03-23,175
2024-03-30,181
2024-04-06,150
2024-04-13,178
2024-04-20,154
2024-04-27,151
```

# Planning diagnostic
{"message": "check must reference distinct observation dates shown in the released case", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
