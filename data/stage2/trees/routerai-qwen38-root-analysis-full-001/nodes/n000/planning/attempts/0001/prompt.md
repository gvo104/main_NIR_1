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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Complete released history for short_lag
```csv
date,admissions
2022-10-01,921
2022-10-08,1316
2022-10-15,1674
2022-10-22,2292
2022-10-29,4188
2022-11-05,6413
2022-11-12,8595
2022-11-19,10974
2022-11-26,18185
2022-12-03,26853
2022-12-10,24039
2022-12-17,21615
2022-12-24,19634
2022-12-31,19482
2023-01-07,14078
2023-01-14,7191
2023-01-21,4492
2023-01-28,3092
2023-02-04,2597
2023-02-11,2177
2023-02-18,1908
2023-02-25,1649
2023-03-04,1504
2023-03-11,1372
2023-03-18,1415
2023-03-25,1331
2023-04-01,1295
2023-04-08,1199
2023-04-15,1077
2023-04-22,982
2023-04-29,903
2023-05-06,994
2023-05-13,980
2023-05-20,1116
2023-05-27,974
2023-06-03,939
2023-06-10,935
2023-06-17,873
2023-06-24,813
2023-07-01,836
2023-07-08,699
2023-07-15,736
2023-07-22,645
2023-07-29,772
2023-08-05,690
2023-08-12,706
2023-08-19,738
2023-08-26,793
2023-09-02,875
2023-09-09,804
2023-09-16,821
2023-09-23,884
2023-09-30,1026
2023-10-07,1110
2023-10-14,1215
2023-10-21,1470
2023-10-28,1614
2023-11-04,2014
2023-11-11,2776
2023-11-18,3492
2023-11-25,4387
2023-12-02,5962
2023-12-09,7510
2023-12-16,10289
2023-12-23,15727
2023-12-30,21685
2024-01-06,19550
2024-01-13,15909
2024-01-20,13305
2024-01-27,13027
2024-02-03,11967
2024-02-10,11635
2024-02-17,11127
2024-02-24,10873
2024-03-02,10815
2024-03-09,9417
2024-03-16,7327
2024-03-23,6049
2024-03-30,5576
2024-04-06,5073
2024-04-13,4073
2024-04-20,2944
2024-04-27,2421
2024-05-04,1485
2024-05-11,852
2024-05-18,684
2024-05-25,611
2024-06-01,591
2024-06-08,511
2024-06-15,519
2024-06-22,441
2024-06-29,356
2024-07-06,342
2024-07-13,367
2024-07-20,325
2024-07-27,273
2024-08-03,276
2024-08-10,275
2024-08-17,275
2024-08-24,274
2024-08-31,262
2024-09-07,223
2024-09-14,319
2024-09-21,293
2024-09-28,223
2024-10-05,287
2024-10-12,261
2024-10-19,548
2024-10-26,1070
2024-11-02,1440
2024-11-09,2516
```

# Complete released history for long_lag
```csv
date,admissions
2022-10-01,891
2022-10-08,1276
2022-10-15,1618
2022-10-22,2243
2022-10-29,4108
2022-11-05,6303
2022-11-12,8521
2022-11-19,10894
2022-11-26,18163
2022-12-03,26602
2022-12-10,24098
2022-12-17,21612
2022-12-24,19632
2022-12-31,19448
2023-01-07,14101
2023-01-14,7231
2023-01-21,4489
2023-01-28,3069
2023-02-04,2410
2023-02-11,2178
2023-02-18,1901
2023-02-25,1657
2023-03-04,1496
2023-03-11,1373
2023-03-18,1428
2023-03-25,1300
2023-04-01,1276
2023-04-08,1200
2023-04-15,1058
2023-04-22,986
2023-04-29,909
2023-05-06,910
2023-05-13,974
2023-05-20,903
2023-05-27,942
2023-06-03,933
2023-06-10,923
2023-06-17,855
2023-06-24,816
2023-07-01,802
2023-07-08,671
2023-07-15,710
2023-07-22,609
2023-07-29,657
2023-08-05,680
2023-08-12,701
2023-08-19,742
2023-08-26,773
2023-09-02,872
2023-09-09,803
2023-09-16,820
2023-09-23,959
2023-09-30,1089
2023-10-07,1116
2023-10-14,1218
2023-10-21,1474
2023-10-28,1610
2023-11-04,1974
2023-11-11,2695
2023-11-18,3422
2023-11-25,4240
2023-12-02,5752
2023-12-09,7178
2023-12-16,9886
2023-12-23,15134
2023-12-30,21030
2024-01-06,18938
2024-01-13,15291
2024-01-20,12801
2024-01-27,12448
2024-02-03,11317
2024-02-10,11018
2024-02-17,10767
2024-02-24,10454
2024-03-02,10500
2024-03-09,9113
2024-03-16,7268
2024-03-23,5911
2024-03-30,5445
2024-04-06,4951
2024-04-13,3957
2024-04-20,2860
2024-04-27,2337
```
