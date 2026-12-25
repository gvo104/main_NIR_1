# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n003. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Observed: Strong annual seasonality - Dec/Jan peaks (1300-1700), summer lows (0-50). Two issue dates show different data availability. Short lag (14d): data through 2024-11-09=55, rising trend (7→55), annual analogue 2023-11-25=178 available. Long lag (203d): data ends 2024-04-27=163, no summer/fall data, annual analogue 2023-11-18=123 available. 28/35 origins are short lag (14d), 7 are long lag (161-203d). Hypotheses: (1) annual analogue provides good baseline for both regimes; (2) recent trend/momentum is critical for short lag; (3) seasonal model captures shape for long lag where recent data is stale. Need to test: how much weight to give trend vs seasonal level in short lag; whether annual analogue magnitude is stable across years.
```

# Selected planner direction

```json
{"direction_id": "n000-d002", "hypothesis": "A seasonal statistical model captures the recurring annual shape and projects the target week based on the full seasonal cycle, even when recent data is stale. Expected to outperform pure analogue when season shape is consistent but magnitude varies year to year, particularly for long lag.", "implementation_instructions": "Fit SARIMA(p,d,q)(P,D,Q,s) with s=52 using statsmodels. Grid: p in {0,1}, d=0, q in {0,1}, P in {0,1}, D=0, Q in {0,1}. Select by AIC. Compute h = round((target_end_date - last_obs_date).days / 7). Use model.get_forecast(steps=h) and take the mean of the last step. For long_lag h=29, the seasonal component (period 52) handles the projection into November. Fallback: if fitting fails, produces non-finite values, or history has fewer than 52 rows, use the annual analogue. Clip forecast to [0, inf).", "rationale": "Both seasons (2022-23 peak ~1733, 2023-24 peak ~1343) follow the same shape: rise from September, peak Dec/Jan, decline through April, summer low. The consistent shape across years supports a seasonal model that can project 29 weeks ahead.", "title": "SARIMA with Annual Seasonality (s=52)", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "h=29 (2024-04-27 to 2024-11-16). The seasonal component should project into November range. Reference: 2023-11-18=123. Forecast should be in [30, 400], a reasonable November range given both years show 88-178 in mid-November. Verify: 30 <= forecast <= 400 and finite."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Complete released history for the selected check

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
