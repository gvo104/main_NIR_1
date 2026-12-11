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

sample_id: n001. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Observed: weekly nonnegative CA flu admissions show strong winter peaks and low spring/summer. Short_lag issue 2024-11-13 has data through 2024-11-09, 14d before target; recent 30,30,70,130,89,142 and prior-year Nov 231,459. Long_lag issue 2024-11-06 has data through 2024-04-27, 203d before target; recent spring 150-181, prior-year Nov 360 and prior spring 26. Observed facts: seasonal gap, two issue dates, lag regimes. Hypotheses: recent momentum helps only when last obs within ~28d; same-season prior-year evidence is more useful for long lag; peak magnitude varies by season so scaling/trend may matter. Need test whether exact week, latest value, or recent trend dominate.
```

# Selected planner direction

```json
{"direction_id": "n000-d000", "hypothesis": "Primary signal is the admission count nearest target_end-364 days. Expected effect: high winter forecast when target is Nov/Dec and recent data are old; plausible for long_lag and acceptable short_lag baseline. Assumption: the nearest previous-year week is a representative season.", "implementation_instructions": "Parse date,admissions and target_end. cand=target_end-364d. If a row exists within 7 days of cand, output that row's admissions; choose closest date, ties later. Minimum: one prior-year week. Fallback: median of rows within 28d of cand, else overall median, else 0. Short_lag maps to 2023-11-25=459; long_lag maps to 2023-11-18=360. No future dates.", "rationale": "long_lag has 2023-11-18=360 while last 2024-04-27=151, so prior-year November is more relevant to 2024-11-16.", "title": "Same-week prior-year analogue", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "target_end-364=2023-11-18; exact/nearest analogue branch returns 360."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
