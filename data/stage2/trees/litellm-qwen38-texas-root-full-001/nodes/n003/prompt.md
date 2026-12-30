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

sample_id: n003. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Observed facts: both released histories show annual flu seasonality: summer lows near 0-100, autumn rises, winter peaks 1500-2200, spring declines. short_lag contains a 2024 late-autumn upturn (2024-10-05=2 to 2024-11-09=182) and its last observation is 14 days before target, so recent level/slope are directly testable. long_lag ends 2024-04-27=150, 203 days before target, so current level is stale; prior-year autumn values (e.g. 2023-11-18=373) are the main calendar evidence. History length 83-138, max gap 7 days, lags vary 14-203 days. The two cases are independent issue dates. Selected mechanisms: recent level, 52-week analogue, recent slope. Hypotheses: short-run persistence helps short_lag; 52-week analogue helps when the prior same date exists; recent slope may overstate short upturns. Must test whether 2024-25 autumn follows 2023-24 shape or momentum.
```

# Selected planner direction

```json
{"direction_id": "n000-d002", "hypothesis": "Primary signal is recent slope/momentum. If the last two published weeks define a stable weekly change, extrapolate by calendar weeks to target; plausible in short_lag during rapid autumn upturns, less reliable across a seasonal gap.", "implementation_instructions": "Let d1,d2 be the last two distinct weekly dates, d2 latest, y1,y2 values. h=(target_end_date-d2).days/7; slope=(y2-y1)/((d2-d1).days/7); forecast=max(0, y2+h*slope). Minimum: two rows at least 7 days apart; otherwise forecast last y, or 0 if none. Do not use future rows. For short_lag d1=2024-10-26, d2=2024-11-09, h=2, slope=119/3=39.667, forecast=261.333. For long_lag d1=2024-04-20=190, d2=2024-04-27=150, h=29, slope=-40, forecast clamps to 0; this branch tests whether a decay trend should beat seasonal analogue.", "rationale": "short_lag recent_rows rise from 2024-10-26=63 to 2024-11-09=182 over three weeks, giving a positive slope available before target 2024-11-23.", "title": "Two-Point Linear Trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-09"], "expected": "With y1=63, y2=182, h=(2024-11-23-2024-11-09).days/7=2, slope=(182-63)/3=39.667; expected forecast=182+2*39.667=261.333, finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Complete released history for the selected check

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
