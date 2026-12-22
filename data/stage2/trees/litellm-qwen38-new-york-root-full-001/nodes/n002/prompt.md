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

sample_id: n002. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Observed: Two flu seasons (2022-23 peak ~1733 Dec; 2023-24 peak ~1343 Dec with prolonged Jan-Feb plateau ~770-793). Summer values drop to 0-10. Short_lag shows season onset: values jump from 0-7 to 55 (2024-11-09), target 2 weeks later. Long_lag has 203-day gap (last obs 2024-04-27=163, target 2024-11-16), showing only the tail of 2023-24 season. Both targets fall in early flu season (mid-Nov). Hypotheses: (1) annual analogy from same period last year captures seasonal magnitude; (2) recent level is informative only when lag is short; (3) short-term trend reflects onset momentum but is unreliable over long gaps. The 2024-25 onset appears comparable to 2023-24 (55 vs 88 at similar week). Need to test whether linear extrapolation of onset is stable.
```

# Selected planner direction

```json
{"direction_id": "n000-d001", "hypothesis": "Flu admissions are strongly seasonal with a ~52-week cycle. The value from the same calendar period in the prior year is a robust baseline for the target week, regardless of the observation lag. This works in both short_lag and long_lag because prior-year data is always present in the history.", "implementation_instructions": "Read history.csv, parse dates. Compute target_date from task.json. Compute analogue_date = target_date - 364 days. Find the row in history whose date is closest to analogue_date (within 7 days). prediction = that row's admissions. If no row within 7 days, use the median of all observations. Clamp to max(0, prediction). Write {\"prediction\": prediction} to ./working/prediction.json.", "rationale": "In long_lag, target 2024-11-16 maps to 2023-11-18 (123 admissions) via 52-week offset. In short_lag, target 2024-11-23 maps to 2023-11-25 (178 admissions). Both are in the history and represent the same phase of the flu season.", "title": "Seasonal naive: annual analogue at same calendar week", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "target 2024-11-16 minus 364 days = 2023-11-18. History contains 2023-11-18 with admissions=123. prediction = 123."}}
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
