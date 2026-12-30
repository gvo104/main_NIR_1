# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n002. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Strong annual seasonality: peaks Dec-Jan (2022-23: ~1100, 2023-24: ~577), troughs Jul-Aug (single digits). Short-lag case shows clear seasonal ramp (2→34 over 6 weeks); long-lag case ends in April declining phase with 203-day gap to November target. Both years share similar seasonal shape but differ in peak intensity (~2x). Observed facts: no intra-season gaps >7 days; inter-season gaps up to 203 days; last row lags target by 14–203 days. Hypotheses to test: (1) calendar-aligned last-year value captures seasonal timing; (2) recent linear slope extrapolates validly over 2 weeks; (3) last observation approximates current level only when in-season. The two issue dates confirm data availability is season-dependent.
```

# Selected planner direction

```json
{"direction_id": "n000-d001", "hypothesis": "Short-term momentum: during seasonal ramp or decline, admissions follow an approximately linear trajectory over 4-6 weeks. Primary signal is the slope of recent observations. Most reliable in short_lag where data is in-season and trending; unreliable in long_lag where the last observations are from a different season.", "implementation_instructions": "1. Take the last min(6, available) observations from history.csv. 2. Assign x = 0,1,...,n-1 (index from first of these). 3. Fit y = a + b*x via ordinary least squares. 4. Compute weeks_ahead = (target_end_date - last_obs_date).days / 7.0. 5. Forecast = a + b*(n-1 + weeks_ahead). 6. Clamp to max(0, forecast). 7. If fewer than 3 observations available, fall back to the last observation value. In long_lag regime (gap > 60 days), the linear extrapolation over ~29 weeks from the April declining trend will produce a negative value, clamped to 0, serving as a conservative lower bound. The model should still execute successfully in both regimes.", "rationale": "In short_lag, the last 6 observations (2,1,5,12,27,34) show a clear accelerating ramp with a positive linear slope of ~7 admissions/week over the 6-week window, supporting 2-week linear extrapolation to the target.", "title": "Recent Linear Trend Extrapolation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-05"], "expected": "Last 6 points: x=0..5, y=[2,1,5,12,27,34]. OLS: slope=7.0, intercept=-4.0. weeks_ahead=(2024-11-23 - 2024-11-09)/7=2. Forecast = -4 + 7*(5+2) = -4+49 = 45. In long_lag, extrapolating the April decline 29 weeks forward gives a large negative, clamped to 0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Complete released history for the selected check

```csv
date,admissions
2022-10-01,10
2022-10-08,12
2022-10-15,28
2022-10-22,39
2022-10-29,106
2022-11-05,155
2022-11-12,256
2022-11-19,386
2022-11-26,801
2022-12-03,1102
2022-12-10,956
2022-12-17,733
2022-12-24,578
2022-12-31,555
2023-01-07,433
2023-01-14,173
2023-01-21,68
2023-01-28,73
2023-02-04,28
2023-02-11,31
2023-02-18,28
2023-02-25,31
2023-03-04,24
2023-03-11,16
2023-03-18,12
2023-03-25,30
2023-04-01,37
2023-04-08,25
2023-04-15,37
2023-04-22,25
2023-04-29,19
2023-05-06,24
2023-05-13,30
2023-05-20,25
2023-05-27,37
2023-06-03,22
2023-06-10,21
2023-06-17,20
2023-06-24,13
2023-07-01,8
2023-07-08,11
2023-07-15,10
2023-07-22,12
2023-07-29,10
2023-08-05,12
2023-08-12,13
2023-08-19,9
2023-08-26,12
2023-09-02,9
2023-09-09,15
2023-09-16,18
2023-09-23,20
2023-09-30,18
2023-10-07,21
2023-10-14,18
2023-10-21,27
2023-10-28,21
2023-11-04,34
2023-11-11,54
2023-11-18,71
2023-11-25,102
2023-12-02,165
2023-12-09,205
2023-12-16,253
2023-12-23,464
2023-12-30,576
2024-01-06,511
2024-01-13,380
2024-01-20,335
2024-01-27,275
2024-02-03,272
2024-02-10,250
2024-02-17,262
2024-02-24,318
2024-03-02,331
2024-03-09,267
2024-03-16,250
2024-03-23,212
2024-03-30,201
2024-04-06,182
2024-04-13,186
2024-04-20,122
2024-04-27,88
2024-05-04,43
2024-05-11,13
2024-05-18,10
2024-05-25,9
2024-06-01,9
2024-06-08,8
2024-06-15,9
2024-06-22,6
2024-06-29,6
2024-07-06,8
2024-07-13,5
2024-07-20,4
2024-07-27,3
2024-08-03,4
2024-08-10,6
2024-08-17,1
2024-08-24,3
2024-08-31,3
2024-09-07,1
2024-09-14,6
2024-09-21,7
2024-09-28,4
2024-10-05,2
2024-10-12,1
2024-10-19,5
2024-10-26,12
2024-11-02,27
2024-11-09,34
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
