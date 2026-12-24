# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n003. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Strong annual seasonality: peaks Nov-Dec (2022: 3159, 2023: 1810), summer troughs 15-60. 2023-24 season ~40% milder than 2022-23. Short lag (14d, 28/35 origins): recent data available, values rising Oct-Nov (30→142). Long lag (161-203d, 7/35 origins): last obs is spring, target is Nov; must rely on prior-year pattern. Facts: 52-week alignment works (target-364d exists in both cases). Hypotheses: (1) seasonal ratio stable within season, (2) linear trend extrapolates 1-2 weeks in rising phase, (3) annual analogue is reasonable prior without recent data. Histories differ slightly (3159 vs 3160 peak) confirming independent issue dates.
```

# Selected planner direction

```json
{"direction_id": "n000-d002", "hypothesis": "During the rising phase of flu season (Oct-Jan), a linear trend fitted to the last 6 weekly observations extrapolates 1-2 weeks ahead to capture accelerating admissions. Expected to outperform naive when the trend is steeply upward. Primary signal: current momentum in the seasonal rise.", "implementation_instructions": "1. Read history.csv, parse dates. 2. Read task.json for target_end_date. 3. Compute gap_days = (target_end_date - last_date).days. 4. If gap_days <= 28 and at least 3 observations available: take the last min(6, n) observations in date order. 5. Assign x = 0, 1, 2, ..., n-1 to these observations. 6. Fit OLS linear regression y = a + b*x using numpy or statsmodels. 7. Compute x_target = (n-1) + gap_days/7. 8. forecast = a + b * x_target. 9. If gap_days > 28 (long-lag regime): fallback to annual analogue (find row closest to target_end_date - 364 days within 14 days; use its value). 10. If fewer than 3 observations: fallback to annual analogue. 11. Clip forecast to max(0, value). The linear trend captures the upward momentum visible in the short-lag recent_rows and should improve over naive during the steepest part of the seasonal rise.", "rationale": "In short_lag, the last 6 values (30,30,70,130,89,142 from 2024-10-05 to 2024-11-09) show a clear upward trend with slope approximately 23/week. Linear extrapolation to 2024-11-23 gives about 184, between naive (142) and annual analogue (459), reflecting ongoing seasonal acceleration.", "title": "Linear Trend Extrapolation on Recent Weeks", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-11-09"], "expected": "Fit to 6 points: x=0..5, y=30,30,70,130,89,142. OLS slope=398.5/17.5=22.77, intercept=81.83-22.77*2.5=24.90. x_target=5+14/7=7. Predicted=24.90+22.77*7=184.3. Forecast should be approximately 184 (tolerance +/-5 for floating point)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Complete released history for the selected check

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
