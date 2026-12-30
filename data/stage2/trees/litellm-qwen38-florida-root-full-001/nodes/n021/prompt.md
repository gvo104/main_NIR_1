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

sample_id: n021. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d001", "hypothesis": "For long lags, a previous-year same-date level plus a halved absolute offset from the latest released week to its previous-year counterpart should capture current-season intensity more safely than multiplicative ratio scaling; short lags use the latest observation. Expected effect is lower long-lag MAE by avoiding over-scaling of a prior-year seasonal anchor.", "implementation_instructions": "1) Read and sort ./input/history.csv; if empty, write prediction 0. 2) Read target_end_date from ./input/task.json. 3) Let last_date be the maximum date and last_val its admissions float. 4) Compute lag_days = (target_end_date - last_date).days. 5) If lag_days <= 28, set prediction = last_val. 6) Otherwise compute seasonal_date = target_end_date - 364 days and find the closest row within 35 days, breaking ties by earliest date; set T to that row's admissions float, or T = last_val if no such row exists. 7) Compute offset_date = last_date - 364 days and find the closest row within 35 days; if found, D = last_val - counterpart float admissions, otherwise D = 0. 8) Shrink D to 0.5 * D and cap D to +/- 0.75 * max(T, last_val, 1.0). 9) Set prediction = T + D. 10) If prediction is not finite or negative, replace it with 0. 11) Create ./working if needed and write exactly {\"prediction\": prediction}. No division is used; missing seasonal or counterpart rows have explicit fallbacks.", "rationale": "In the fixed long_lag case, 2024-04-27=266 and 2023-04-29=137 show a +129 absolute current-season deviation, while 2023-11-18=652 is the previous-year November anchor. The parent would scale the November anchor by a multiplicative ratio derived from April, whereas a shrunk additive offset uses the same information more conservatively.", "title": "Shrunk additive offset for long lags", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "Under the stated closest-row rule, seasonal anchor T=2023-11-18=652; latest offset uses 2024-04-27=266 minus 2023-04-29=137, so D=129, halved D=64.5, and prediction is 716.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 742.4886352047546. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Robust multi-week median ratio with seasonal window average for weekly Florida influenza hospital admissions.

Mechanism:
  1. Compute seasonal window: find all rows within ±21 days of (target_end_date - 364d).
     If any exist, seasonal_target = mean of their admissions; else seasonal_target = None.
  2. Compute ratio pairs: for each of the last min(8, len(df)) rows, find the row closest
     to (row.date - 364d) within 14 days. If found and its value > 0, compute
     ratio_i = row.admissions / counterpart.admissions.
  3. If at least 3 valid ratio pairs: ratio = median(ratio_pairs), capped to [0.3, 3.0].
     If fewer than 3: ratio = 1.0.
  4. If seasonal_target is None: forecast = last_obs_val.
     Else: forecast = seasonal_target * ratio.

Applicability: Works for both short-lag and long-lag origins. The multi-week median
ratio reduces variance compared to the parent's single-week ratio, and the seasonal
window average provides a more robust baseline than a single point.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - seasonal_target_date = 2023-11-18; rows within ±21d exist (e.g. 2023-11-18=652)
    → seasonal_target ≈ 652 (or mean of nearby weeks)
  - Last 8 rows include 2024-04-27(266) whose counterpart 2023-04-29(137) is 1 day away
    → ratio pair ≈ 1.94; other April pairs also > 1
  - Median of ≥3 pairs > 1, capped to [0.3, 3.0]
  - forecast = seasonal_target * ratio > 652  ✓ matches check expectation
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    last_obs_val = float(df.iloc[-1]["admissions"])

    # Step 1: Compute seasonal window around (target_end_date - 364d)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)
    seasonal_mask = (df["date"] - seasonal_target_date).abs() <= pd.Timedelta(days=21)
    seasonal_rows = df[seasonal_mask]

    if len(seasonal_rows) > 0:
        seasonal_target = float(seasonal_rows["admissions"].mean())
    else:
        seasonal_target = None

    # Step 2: Compute ratio pairs from last min(8, len(df)) rows
    n_ratio_rows = min(8, len(df))
    recent_rows = df.iloc[-n_ratio_rows:]

    ratio_pairs = []
    for _, row in recent_rows.iterrows():
        counterpart_target = row["date"] - pd.Timedelta(days=364)
        date_diffs = (df["date"] - counterpart_target).abs()
        idx = date_diffs.idxmin()
        min_gap = date_diffs.min()

        if min_gap <= pd.Timedelta(days=14):
            counterpart_val = float(df.loc[idx, "admissions"])
            if counterpart_val > 0:
                ratio_i = float(row["admissions"]) / counterpart_val
                ratio_pairs.append(ratio_i)

    # Step 3: Determine ratio
    if len(ratio_pairs) >= 3:
        ratio = float(np.median(ratio_pairs))
        ratio = max(0.3, min(3.0, ratio))
    else:
        ratio = 1.0

    # Step 4: Compute forecast
    if seasonal_target is None:
        forecast = last_obs_val
    else:
        forecast = seasonal_target * ratio

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
