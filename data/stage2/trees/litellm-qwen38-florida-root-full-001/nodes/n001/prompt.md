# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n001. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Observed: Two full flu seasons show strong annual seasonality with Dec-Jan peaks (1200-1400) and Jul-Aug troughs (40-160). Short-lag (28/35 origins, 14-day gap): recent uptick visible (Nov 9=347 after Oct 12=17), mirroring Nov 2023 (462 to 701). Long-lag (7/35 origins, 161-203 day gap): data ends ~April, must predict Nov peak from stale data. Hypotheses (untested): (1) year-over-year similarity suffices for pure analogue; (2) current season intensity differs from last year, making ratio scaling useful; (3) recent momentum dominates in short-lag. The two released histories differ slightly in values (revisions), confirming independent snapshots.
```

# Selected planner direction

```json
{"direction_id": "n000-d000", "hypothesis": "Primary signal: admissions at the same calendar period one year prior. Expected effect: captures the seasonal peak/trough pattern. Plausible in both lag regimes, especially long_lag where recent data is stale and the seasonal position is the dominant signal.", "implementation_instructions": "1) Read history.csv, parse dates. 2) Compute analogue_date = target_end_date - 364 days (keeps same day-of-week). 3) Find the row in history with date closest to analogue_date (within 14 days). 4) Forecast = admissions at that row. 5) Fallback: if no row within 14 days of analogue_date, use the row with minimum absolute date difference. 6) If history has fewer than 53 rows, fall back to median of all observations. Calendar alignment: always use target_end_date from task.json, never row offsets.", "rationale": "In short_lag, target 2024-11-23 aligns to 2023-11-25 (701); in long_lag, target 2024-11-16 aligns to 2023-11-18 (652). Both are in the rising phase of flu season, matching the expected seasonal shape.", "title": "Annual Analogue (same week last year)", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "Target 2024-11-23 minus 364d = 2023-11-24, nearest Saturday in history is 2023-11-25 with admissions=701. Forecast=701. Invariant: output equals the admissions value at the history date closest to target_end_date minus 364 days."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Complete released history for the selected check

```csv
date,admissions
2022-10-01,78
2022-10-08,113
2022-10-15,101
2022-10-22,124
2022-10-29,241
2022-11-05,290
2022-11-12,453
2022-11-19,517
2022-11-26,743
2022-12-03,921
2022-12-10,789
2022-12-17,846
2022-12-24,1024
2022-12-31,1244
2023-01-07,1325
2023-01-14,702
2023-01-21,593
2023-01-28,423
2023-02-04,354
2023-02-11,300
2023-02-18,235
2023-02-25,215
2023-03-04,178
2023-03-11,179
2023-03-18,211
2023-03-25,158
2023-04-01,165
2023-04-08,185
2023-04-15,130
2023-04-22,152
2023-04-29,137
2023-05-06,128
2023-05-13,132
2023-05-20,140
2023-05-27,141
2023-06-03,148
2023-06-10,166
2023-06-17,148
2023-06-24,165
2023-07-01,158
2023-07-08,144
2023-07-15,138
2023-07-22,110
2023-07-29,132
2023-08-05,131
2023-08-12,133
2023-08-19,152
2023-08-26,160
2023-09-02,172
2023-09-09,150
2023-09-16,156
2023-09-23,172
2023-09-30,168
2023-10-07,227
2023-10-14,213
2023-10-21,291
2023-10-28,313
2023-11-04,443
2023-11-11,462
2023-11-18,652
2023-11-25,701
2023-12-02,743
2023-12-09,761
2023-12-16,843
2023-12-23,989
2023-12-30,1352
2024-01-06,1414
2024-01-13,1070
2024-01-20,908
2024-01-27,835
2024-02-03,711
2024-02-10,828
2024-02-17,678
2024-02-24,619
2024-03-02,538
2024-03-09,536
2024-03-16,516
2024-03-23,423
2024-03-30,404
2024-04-06,312
2024-04-13,326
2024-04-20,239
2024-04-27,262
2024-05-04,141
2024-05-11,85
2024-05-18,91
2024-05-25,97
2024-06-01,77
2024-06-08,81
2024-06-15,80
2024-06-22,64
2024-06-29,62
2024-07-06,56
2024-07-13,78
2024-07-20,59
2024-07-27,41
2024-08-03,54
2024-08-10,42
2024-08-17,45
2024-08-24,41
2024-08-31,38
2024-09-07,55
2024-09-14,79
2024-09-21,44
2024-09-28,46
2024-10-05,53
2024-10-12,17
2024-10-19,135
2024-10-26,113
2024-11-02,101
2024-11-09,347
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
