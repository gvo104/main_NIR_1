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
Both histories show a strong annual cycle: summer trough (~300-900), autumn rise, Dec-Jan peak (19k-27k), spring decline. Short_lag (14-day horizon) has 6 recent points in sharp exponential ascent (287→2516, ~2.5×/wk); last obs is 14 days before target. Long_lag (203-day horizon) ends at spring decline (2337 on 2024-04-27), requiring a 7-month projection into next season onset. 28/35 origins are short_lag, 7 are long_lag. Observed: seasonal shape is remarkably stable across the two issue dates (peaks within 5%). Hypotheses: (1) year-over-year amplitude is similar (untested—only 2 seasons visible); (2) exponential trend in the rise phase persists for 2 more weeks; (3) seasonal indices computed from 2+ years generalize. The two histories differ slightly in values (different vintages) but share the same seasonal skeleton.
```

# Selected planner direction

```json
{"direction_id": "n000-d002", "hypothesis": "The seasonal shape (relative weekly pattern within the year) is stable across years, but the overall level varies. By estimating seasonal indices from all available data and multiplying by an independent level estimate, we capture both the shape and the current magnitude. Expected to work in both lag regimes, with the level estimation method adapting to data availability.", "implementation_instructions": "Step 1: Compute a centered 4-week moving average (or 52-week if available) to detrend. Step 2: Compute ratio-to-moving-average for each observation; group by ISO week number; average within each week to get seasonal indices (normalize so their mean=1). Step 3: Estimate level. For short_lag (h≤4): level = geometric mean of last 4 observations divided by their seasonal index (deseasonalize). For long_lag (h>4): level = last year's value at the same ISO week divided by its seasonal index (i.e., last year's deseasonalized level). Step 4: prediction = level × seasonal_index[ISO_week(target_end_date)]. Minimum data: 104+ rows for reliable indices (2 full years); fallback to 52+ rows with a single-year index. If fewer than 52 rows, use a fixed seasonal template: assign indices based on a standard flu curve (trough=1.0 in weeks 26-32, rising to peak=1.0 in weeks 5-7, with linear interpolation). Calendar alignment: use ISO week number of target_end_date. The seasonal index for late November (ISO week 47-48) is approximately 1.5-2.0× the annual mean in both histories.", "rationale": "The two released histories (different issue dates) show nearly identical seasonal shapes—peaks within 5% of each other, troughs within 10%. This supports the assumption that seasonal indices are stable. In short_lag, the level can be estimated from recent data; in long_lag, from the last year's level at the same seasonal position.", "title": "Multiplicative Seasonal Index with Level Estimation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09", "2023-11-25"], "expected": "ISO week of 2024-11-23 is week 47. Seasonal index for week 47 ≈ 4387/(annual_mean) where annual_mean≈5500, giving index≈0.80. Level from last 4 obs (1070,1440,2516 and one more) deseasonalized ≈ 2000-3000. Prediction = level × 0.80 ≈ 1600-2400. Cross-check: 2023-11-25 (week 47) was 4387; if level is similar, prediction should be 3000-5000. The method should produce a value between 2000 and 5000."}}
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
