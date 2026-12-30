# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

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

# Independent sample

sample_id: n002. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Observed facts: both released histories show annual flu seasonality: summer lows near 0-100, autumn rises, winter peaks 1500-2200, spring declines. short_lag contains a 2024 late-autumn upturn (2024-10-05=2 to 2024-11-09=182) and its last observation is 14 days before target, so recent level/slope are directly testable. long_lag ends 2024-04-27=150, 203 days before target, so current level is stale; prior-year autumn values (e.g. 2023-11-18=373) are the main calendar evidence. History length 83-138, max gap 7 days, lags vary 14-203 days. The two cases are independent issue dates. Selected mechanisms: recent level, 52-week analogue, recent slope. Hypotheses: short-run persistence helps short_lag; 52-week analogue helps when the prior same date exists; recent slope may overstate short upturns. Must test whether 2024-25 autumn follows 2023-24 shape or momentum.
```

# Selected planner direction

```json
{"direction_id": "n000-d001", "hypothesis": "Primary signal is annual seasonality. When target_end_date has a published value exactly 52 weeks earlier, that value estimates the target, especially in long_lag where current-season data are missing and the prior autumn is the best calendar match.", "implementation_instructions": "No training; lookup only, so information availability is exact and no historical release-date approximation is needed. Compute d0=target_end_date-364 days. If a history row equals d0, forecast=that admissions value. If not, use the row closest to d0 within 14 days. Minimum: one row within 14 days of d0. Fallback: mean last 3 if no such row, else 0. Never use rows after issue_date. For short_lag d0=2023-11-25 gives 534; for long_lag d0=2023-11-18 gives 373.", "rationale": "long_lag target 2024-11-16 is 52 weeks after calendar_rows date 2023-11-18 with admissions 373; history ends 2024-04-27, so current level is stale.", "title": "52-Week Calendar Analogue", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "Because 2023-11-18 + 364 days = 2024-11-16, the exact analogue branch returns 373. Check that the forecast equals 373, finite nonnegative, and no later 2024 row is used."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Complete released history for the selected check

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
