# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n003. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Strong annual seasonality: peaks Dec/Jan (26853 in 2022, 21685 in 2023), summer troughs 200-1000. Rapid onset Oct-Nov, decline Mar-Apr. Short lag (14d, 28 origins): last obs is 1 week before target; recent 6-week trend shows accelerating rise (287→2516). Long lag (161-203d, 7 origins): last obs is end of season (Apr); target is mid next season, 203-day gap. Facts: both histories show clear seasonal cycle; long-lag has no data near target. Hypotheses: (1) same-Saturday-last-year approximates seasonal level, (2) last value anchors short-horizon forecast, (3) linear trend on recent window captures onset rate. The 2023-24 peak was ~20% below 2022-23, indicating year-to-year amplitude variability.
```

# Selected planner direction

```json
{"direction_id": "n000-d002", "hypothesis": "A linear trend fitted to the most recent up-to-8 observations captures the direction and rate of change. For short-lag origins during seasonal onset (w<=4 weeks), this extrapolates the rising trajectory. For long-lag origins the trend is declining (end of season) and the target is far ahead in the next season, so a fallback to the annual analogue is triggered.", "implementation_instructions": "Take the last min(8, n) observations from history.csv. Assign x=0,1,...,m-1 (m = number used). Fit OLS: y = a + b*x. Compute w = (target_end_date - last_obs_date).days / 7. If w <= 4: prediction = a + b*(m-1+w), clipped to >= 0. If w > 4: fall back to annual analogue (target_end_date - 364 days, find matching row). Minimum data: 2 rows for trend; 1 row for naive fallback. Calendar alignment: w is computed from actual dates in task.json and history.csv, not row offsets. For long_lag (w=29), the fallback triggers and prediction = 3422 (same as annual analogue).", "rationale": "In the short_lag case, the 6 most recent values (287, 261, 548, 1070, 1440, 2516) give OLS slope ≈ 434/week and intercept ≈ -66. Extrapolating 2 weeks beyond the last point (x=7) yields ≈ 2975, between the naive 2516 and the annual analogue 4387.", "title": "Linear trend on recent 8-week window", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-11-09"], "expected": "OLS on 6 points (x=0..5, y=287,261,548,1070,1440,2516): slope=45612/105=434.4, intercept=-394/6=-65.7. Target at x=7: -65.7+434.4*7=2975. Prediction should be approximately 2975 (tolerance ±10)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Complete released history for the selected check

```csv
date,admissions
2022-10-01,921
2022-10-08,1316
2022-10-15,1674
2022-10-22,2292
2022-10-29,4188
2022-11-05,6413
2022-11-12,8595
2022-11-19,10974
2022-11-26,18185
2022-12-03,26853
2022-12-10,24039
2022-12-17,21615
2022-12-24,19634
2022-12-31,19482
2023-01-07,14078
2023-01-14,7191
2023-01-21,4492
2023-01-28,3092
2023-02-04,2597
2023-02-11,2177
2023-02-18,1908
2023-02-25,1649
2023-03-04,1504
2023-03-11,1372
2023-03-18,1415
2023-03-25,1331
2023-04-01,1295
2023-04-08,1199
2023-04-15,1077
2023-04-22,982
2023-04-29,903
2023-05-06,994
2023-05-13,980
2023-05-20,1116
2023-05-27,974
2023-06-03,939
2023-06-10,935
2023-06-17,873
2023-06-24,813
2023-07-01,836
2023-07-08,699
2023-07-15,736
2023-07-22,645
2023-07-29,772
2023-08-05,690
2023-08-12,706
2023-08-19,738
2023-08-26,793
2023-09-02,875
2023-09-09,804
2023-09-16,821
2023-09-23,884
2023-09-30,1026
2023-10-07,1110
2023-10-14,1215
2023-10-21,1470
2023-10-28,1614
2023-11-04,2014
2023-11-11,2776
2023-11-18,3492
2023-11-25,4387
2023-12-02,5962
2023-12-09,7510
2023-12-16,10289
2023-12-23,15727
2023-12-30,21685
2024-01-06,19550
2024-01-13,15909
2024-01-20,13305
2024-01-27,13027
2024-02-03,11967
2024-02-10,11635
2024-02-17,11127
2024-02-24,10873
2024-03-02,10815
2024-03-09,9417
2024-03-16,7327
2024-03-23,6049
2024-03-30,5576
2024-04-06,5073
2024-04-13,4073
2024-04-20,2944
2024-04-27,2421
2024-05-04,1485
2024-05-11,852
2024-05-18,684
2024-05-25,611
2024-06-01,591
2024-06-08,511
2024-06-15,519
2024-06-22,441
2024-06-29,356
2024-07-06,342
2024-07-13,367
2024-07-20,325
2024-07-27,273
2024-08-03,276
2024-08-10,275
2024-08-17,275
2024-08-24,274
2024-08-31,262
2024-09-07,223
2024-09-14,319
2024-09-21,293
2024-09-28,223
2024-10-05,287
2024-10-12,261
2024-10-19,548
2024-10-26,1070
2024-11-02,1440
2024-11-09,2516
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
