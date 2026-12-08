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

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "For target_lag_days > 14, the parent's annual anchor is the dominant seasonal signal, but using only the single closest prior-year week can be noisy and produces repeated exact anchor forecasts. Add a small fixed weight of 0.1 to the last observed value: prediction = 0.9 * annual_anchor + 0.1 * last_value. Because the last value is months stale for these 7 long-lag origins, it is used only as a guard, not as the main mechanism. Expected effect is a small MAE reduction or lower variance on long-lag origins when the prior-year anchor is an outlier, with limited harm because the annual anchor remains dominant. In the fixed case this moves the forecast by only 10% of the anchor-last gap toward the stale level.", "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date, and ./input/history.csv with columns date, admissions. Parse dates, sort by date, and if issue_date is present keep only rows with date <= issue_date. If 0 rows remain, write 0.0. If 1 row remains, write that admissions value. Compute last_date, last_value, and target_lag_days = (target_end_date - last_date).days. For target_lag_days <= 14, retain the parent short-lag persistence and predict last_value, isolating the long-lag change. For target_lag_days > 14, if there are at least 55 rows, set anchor_date = target_end_date - 364 days and annual_anchor to the admissions value at the history date closest to anchor_date; if there are fewer than 55 rows, predict the median of all admissions and stop. If annual_anchor is finite, prediction = 0.9 * annual_anchor + 0.1 * last_value; otherwise prediction = median of all admissions. Clip the prediction to a finite nonnegative number and write it to ./working/prediction.json as {\"prediction\": number}. No division is used, so zero-denominator handling is covered by the finite/nonnegative guard.", "rationale": "The parent's best regime uses an annual anchor for long-lag origins, and the supplied long_lag case shows the two inputs the method combines: last observed 2024-04-27=2337 and prior-year target anchor 2023-11-18=3422 for target 2024-11-16, so a small stale-level guard is a concrete refinement that preserves the annual mechanism.", "title": "Stale-level guarded annual anchor for long lags", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "long_lag target_lag=203 triggers the guarded annual branch; annual anchor 2023-11-18=3422 and last 2024-04-27=2337, prediction=0.9*3422+0.1*2337=3313.5, finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6235.571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Persistence short-lag forecast for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Use pure persistence (last observed
  value). Rationale: linear extrapolation of the last 4 observations over 2 weeks
  amplifies week-to-week noise in flu admissions. Persistence is more stable
  because the 2-week gap is short relative to the seasonal timescale.

- Long-lag regime (target_lag_days > 14): Use annual analogue (value closest
  to target_end_date - 364 days). If history has fewer than 55 rows, use the
  median of all observations.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- Clip to nonnegative.

This is a simplification of the parent (n010) which used trend extrapolation
for short-lag origins. The trend extrapolation produced MAE 6619.21, worse than
the regime-switch ancestor n004 which used pure persistence for short-lag and
achieved MAE 6235.57. The 384-point regression is concentrated on short-lag
origins (28 of 35), indicating the linear slope is a net negative signal at
the 2-week horizon.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: pure persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: annual analogue
            if n_rows >= 55:
                target_minus_52 = target_end_date - pd.Timedelta(days=364)
                date_diffs = (df["date"] - target_minus_52).abs()
                idx = date_diffs.idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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
