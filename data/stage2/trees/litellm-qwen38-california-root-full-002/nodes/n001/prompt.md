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
Strong annual seasonality: peaks Nov-Dec (2022: 3159, 2023: 1810), summer troughs 15-60. 2023-24 season ~40% milder than 2022-23. Short lag (14d, 28/35 origins): recent data available, values rising Oct-Nov (30→142). Long lag (161-203d, 7/35 origins): last obs is spring, target is Nov; must rely on prior-year pattern. Facts: 52-week alignment works (target-364d exists in both cases). Hypotheses: (1) seasonal ratio stable within season, (2) linear trend extrapolates 1-2 weeks in rising phase, (3) annual analogue is reasonable prior without recent data. Histories differ slightly (3159 vs 3160 peak) confirming independent issue dates.
```

# Selected planner direction

```json
{"direction_id": "n000-d000", "hypothesis": "The value from the same week last year (target_end_date minus 364 days) captures seasonal peak magnitude. Most accurate when target falls in flu season (Nov-Feb) and the current season resembles the prior year. Primary signal: year-over-year repetition of seasonal shape and magnitude.", "implementation_instructions": "1. Read history.csv, parse date column as datetime. 2. Read task.json for target_end_date. 3. Compute analogue_date = target_end_date - timedelta(days=364). 4. Find the row in history whose date minimizes abs(date - analogue_date). 5. If min distance <= 7 days: forecast = that row's admissions. 6. If min distance > 7 days but <= 14 days: forecast = that row's admissions (relaxed tolerance). 7. If no row within 14 days: use median of all rows whose ISO week number matches analogue_date's ISO week number and whose year is analogue_date.year. 8. If still no match: use median of all rows from Nov 1 to Jan 31 in the year of analogue_date. 9. If history has fewer than 53 rows: use overall median as fallback. 10. Clip forecast to max(0, value). This is the primary method for long-lag origins (gap > 60 days) where recent data is stale. For short-lag origins it provides a seasonal anchor that may overpredict if the current season is milder.", "rationale": "In long_lag, target 2024-11-16 minus 364d = 2023-11-18, which appears in calendar_rows with admissions=360. In short_lag, target 2024-11-23 minus 364d = 2023-11-25, in calendar_rows with 459. Both align exactly with 52-week offset, confirming the seasonal cycle is stable at weekly resolution.", "title": "Annual Analogue (52-week prior)", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "target_end_date 2024-11-16 minus 364 days = 2023-11-18. History contains 2023-11-18 with admissions=360 (confirmed in calendar_rows). Forecast must equal 360."}}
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
