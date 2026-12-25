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

sample_id: n002. Implement the selected planner direction as a standalone initial model.

# Shared analysis of the released data

```text
Strong annual seasonality: peaks Dec/Jan (26853 in 2022, 21685 in 2023), summer troughs 200-1000. Rapid onset Oct-Nov, decline Mar-Apr. Short lag (14d, 28 origins): last obs is 1 week before target; recent 6-week trend shows accelerating rise (287→2516). Long lag (161-203d, 7 origins): last obs is end of season (Apr); target is mid next season, 203-day gap. Facts: both histories show clear seasonal cycle; long-lag has no data near target. Hypotheses: (1) same-Saturday-last-year approximates seasonal level, (2) last value anchors short-horizon forecast, (3) linear trend on recent window captures onset rate. The 2023-24 peak was ~20% below 2022-23, indicating year-to-year amplitude variability.
```

# Selected planner direction

```json
{"direction_id": "n000-d001", "hypothesis": "The value on the same calendar Saturday one year before the target approximates the seasonal level. Most useful for long-lag origins where no recent data exists near the target, and provides a seasonal reference for short-lag origins where the current season may differ in amplitude from last year.", "implementation_instructions": "Compute analogue_date = target_end_date - 364 days. Find the row in history.csv whose date equals analogue_date (exact match expected since both are Saturdays). prediction = that row's admissions. Minimum data: the analogue_date row must exist in history. Fallback: if no exact match, find the row with date closest to analogue_date within ±7 days. If still not found, use the median of all rows whose dates fall in the same calendar month ±1 month of the previous year. If that fails, use the median of the last 52 rows. For short-lag origins this gives 4387 (2023-11-25) which is higher than the naive 2516, reflecting that the current season is still rising.", "rationale": "In the long_lag case, target_end_date is 2024-11-16; subtracting 364 days gives 2023-11-18 (both Saturdays). The row for 2023-11-18 has admissions=3422, confirmed in calendar_rows. This is the only direct evidence of that calendar position's typical level.", "title": "Annual analogue: same Saturday 52 weeks prior", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "prediction equals 3422. Target 2024-11-16 minus 364 days = 2023-11-18 (both Saturdays, 52 weeks apart). The history row for 2023-11-18 has admissions=3422, matching calendar_rows."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Complete released history for the selected check

```csv
date,admissions
2022-10-01,891
2022-10-08,1276
2022-10-15,1618
2022-10-22,2243
2022-10-29,4108
2022-11-05,6303
2022-11-12,8521
2022-11-19,10894
2022-11-26,18163
2022-12-03,26602
2022-12-10,24098
2022-12-17,21612
2022-12-24,19632
2022-12-31,19448
2023-01-07,14101
2023-01-14,7231
2023-01-21,4489
2023-01-28,3069
2023-02-04,2410
2023-02-11,2178
2023-02-18,1901
2023-02-25,1657
2023-03-04,1496
2023-03-11,1373
2023-03-18,1428
2023-03-25,1300
2023-04-01,1276
2023-04-08,1200
2023-04-15,1058
2023-04-22,986
2023-04-29,909
2023-05-06,910
2023-05-13,974
2023-05-20,903
2023-05-27,942
2023-06-03,933
2023-06-10,923
2023-06-17,855
2023-06-24,816
2023-07-01,802
2023-07-08,671
2023-07-15,710
2023-07-22,609
2023-07-29,657
2023-08-05,680
2023-08-12,701
2023-08-19,742
2023-08-26,773
2023-09-02,872
2023-09-09,803
2023-09-16,820
2023-09-23,959
2023-09-30,1089
2023-10-07,1116
2023-10-14,1218
2023-10-21,1474
2023-10-28,1610
2023-11-04,1974
2023-11-11,2695
2023-11-18,3422
2023-11-25,4240
2023-12-02,5752
2023-12-09,7178
2023-12-16,9886
2023-12-23,15134
2023-12-30,21030
2024-01-06,18938
2024-01-13,15291
2024-01-20,12801
2024-01-27,12448
2024-02-03,11317
2024-02-10,11018
2024-02-17,10767
2024-02-24,10454
2024-03-02,10500
2024-03-09,9113
2024-03-16,7268
2024-03-23,5911
2024-03-30,5445
2024-04-06,4951
2024-04-13,3957
2024-04-20,2860
2024-04-27,2337
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
