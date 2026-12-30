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

sample_id: n001. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Both histories show strong annual seasonality: sharp rise Oct-Nov, peak Dec-Jan, decline by spring, trough Jul-Aug. Short_lag (14-day gap) has recent data showing rapid seasonal upswing (2→34 in 6 weeks), making momentum and recent level informative. Long_lag (203-day gap) ends in late April (86), so no recent data exists for the November target; only the prior year's November value (72) and the overall seasonal shape are usable. Key assumption to test: annual periodicity is stable in timing and amplitude. Hypothesis: seasonal shape repeats but amplitude varies year-over-year. The 28 short-lag origins (14-day gap) dominate scoring, so capturing recent momentum is critical. The 7 long-lag origins require reliance on annual analogy since no recent data is available.
```

# Selected planner direction

```json
{"direction_id": "n000-d000", "hypothesis": "The value at the same calendar position one year prior is the best predictor when no recent data exists (long lag) and a reasonable baseline for short lag. Expected effect: captures seasonal timing and amplitude from the most recent comparable season.", "implementation_instructions": "1) Compute target_minus_1yr = target_end_date - 365 days. 2) Find the row in history whose date is closest to target_minus_1yr (within ±14 days). 3) Forecast = that row's admissions value. 4) If no row within ±14 days, use the mean of the 3 nearest rows. 5) Minimum data: at least one observation in the prior year's corresponding season (Oct-Feb). 6) Fallback: if history has fewer than 53 rows, use the median of all observations in the same calendar month±1. This model is the primary choice for long_lag (lag > 60 days) and a safe baseline for short_lag.", "rationale": "In long_lag, target 2024-11-16 maps to 2023-11-18 (72 admissions), and the seasonal shape is clearly repeated: both years show rapid Nov escalation from ~50 to ~100+ within two weeks.", "title": "Annual Analogue (Seasonal Naive)", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "Forecast equals 72. Target 2024-11-16 minus 365 days = 2023-11-17. The closest Saturday observation is 2023-11-18 (2 days off), which has admissions=72. The model outputs exactly 72."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Complete released history for the selected check

```csv
date,admissions
2022-10-01,10
2022-10-08,12
2022-10-15,28
2022-10-22,39
2022-10-29,106
2022-11-05,161
2022-11-12,268
2022-11-19,400
2022-11-26,861
2022-12-03,1146
2022-12-10,984
2022-12-17,738
2022-12-24,579
2022-12-31,559
2023-01-07,433
2023-01-14,173
2023-01-21,69
2023-01-28,73
2023-02-04,28
2023-02-11,31
2023-02-18,28
2023-02-25,31
2023-03-04,24
2023-03-11,16
2023-03-18,12
2023-03-25,30
2023-04-01,28
2023-04-08,25
2023-04-15,37
2023-04-22,25
2023-04-29,19
2023-05-06,24
2023-05-13,30
2023-05-20,25
2023-05-27,28
2023-06-03,22
2023-06-10,21
2023-06-17,21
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
2023-11-18,72
2023-11-25,102
2023-12-02,165
2023-12-09,205
2023-12-16,254
2023-12-23,464
2023-12-30,577
2024-01-06,511
2024-01-13,380
2024-01-20,335
2024-01-27,275
2024-02-03,272
2024-02-10,250
2024-02-17,262
2024-02-24,299
2024-03-02,331
2024-03-09,269
2024-03-16,258
2024-03-23,216
2024-03-30,204
2024-04-06,182
2024-04-13,186
2024-04-20,122
2024-04-27,86
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
