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

sample_id: n003. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Strong annual seasonality: peaks Dec-Jan (1200-1400), summer trough (40-90). Two full seasons (2022-23, 2023-24) show similar shape. Short lag (14d, 28/35 origins): recent data captures fall ramp-up (53→347 over 6 weeks). Long lag (161-203d, 7 origins): last obs is ~7 months stale (April ~266); must rely on seasonal pattern. Facts: weekly Saturday dates, nonnegative integers, max gap 7 days, history 83-138 rows. Hypotheses: (1) same-week-last-year is a reasonable predictor; (2) recent level is informative only when lag≤14d; (3) multi-year seasonal average is more robust than single-year analogue. Need to test whether 2023-24 peak magnitude (slightly higher) biases last-year analogue upward.
```

# Selected planner direction

```json
{"direction_id": "n000-d002", "hypothesis": "Averaging the target week-of-month across all available years reduces year-to-year noise and gives a more robust seasonal estimate than a single-year analogue. Plausible in both lag regimes when 2+ years cover the target month.", "implementation_instructions": "Determine target month M and week-of-month W from target_end_date (W = ceil(day_of_month / 7), since dates are Saturdays). Find all history rows where month=M and week-of-month=W. Forecast = mean of their admissions. Fallback: if only 1 match, use that value; if 0 matches, fall back to annual analogue (target_end_date - 364 days). No training. Deterministic. For short_lag: W=4 (Nov 23), matches 2023-11-25(701) and 2022-11-26(743), mean=722. For long_lag: W=3 (Nov 16), matches 2023-11-18(652) and 2022-11-19(517), mean=584.5.", "rationale": "In long_lag, calendar_rows shows 2023-11-18=652; the full history also contains 2022-11-19=517 (same week-of-month Nov). Averaging gives 584.5, splitting the difference between the two seasons.", "title": "Seasonal Climatology (multi-year same-week average)", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "Target 2024-11-16 is week 3 of November. 2023-11-18 (week 3 Nov, calendar_rows)=652. 2022-11-19 (week 3 Nov, full history)=517. Forecast=(652+517)/2=584.5. Arithmetic: 652+517=1169, 1169/2=584.5. Output: 584.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
2022-11-12,456
2022-11-19,518
2022-11-26,746
2022-12-03,921
2022-12-10,789
2022-12-17,844
2022-12-24,1024
2022-12-31,1213
2023-01-07,1297
2023-01-14,710
2023-01-21,593
2023-01-28,427
2023-02-04,356
2023-02-11,300
2023-02-18,236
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
2023-06-03,150
2023-06-10,166
2023-06-17,151
2023-06-24,165
2023-07-01,158
2023-07-08,144
2023-07-15,138
2023-07-22,110
2023-07-29,132
2023-08-05,135
2023-08-12,133
2023-08-19,152
2023-08-26,161
2023-09-02,172
2023-09-09,150
2023-09-16,156
2023-09-23,172
2023-09-30,178
2023-10-07,230
2023-10-14,215
2023-10-21,292
2023-10-28,313
2023-11-04,444
2023-11-11,462
2023-11-18,652
2023-11-25,701
2023-12-02,748
2023-12-09,763
2023-12-16,844
2023-12-23,989
2023-12-30,1336
2024-01-06,1416
2024-01-13,1071
2024-01-20,888
2024-01-27,836
2024-02-03,711
2024-02-10,828
2024-02-17,678
2024-02-24,625
2024-03-02,538
2024-03-09,536
2024-03-16,532
2024-03-23,428
2024-03-30,404
2024-04-06,314
2024-04-13,328
2024-04-20,243
2024-04-27,266
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
