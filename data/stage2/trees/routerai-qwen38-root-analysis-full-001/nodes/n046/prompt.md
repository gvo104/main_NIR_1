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

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "For target_lag_days <= 14, the last observed value captures current state but discards the seasonal transition that occurred over the same 2-week interval in the previous year. Scale the last value by a damped prior-year growth factor g = value at target_end_date-364 days / value at last_observed_date-364 days, using forecast = last_value * (1 + 0.5 * (g - 1)). This should reduce under- or over-prediction during onset and decline weeks while damping limits week-to-week noise. Expected benefit is mainly on the 28 short-lag origins when prior-year same-date points are available and g is away from 1; otherwise it falls back to persistence.", "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date, and ./input/history.csv with columns date, admissions. Parse dates, sort by date, and if issue_date is present keep only rows with date <= issue_date. If 0 rows remain, write 0.0. If 1 row remains, write that admissions value. Compute last_date and target_lag_days = (target_end_date - last_date).days. For target_lag_days <= 14, set last_value to the admissions value at last_date. Compute prior_target_date = target_end_date - 364 days and prior_last_date = last_date - 364 days. Find the history date closest to each prior date; break ties by the earlier date. Let a be the admissions value at the closest prior_last_date and b the admissions value at the closest prior_target_date. If a > 0 and b is finite, set g = b / a and prediction = last_value * (1 + 0.5 * (g - 1)); otherwise prediction = last_value. For target_lag_days > 14, retain the parent long-lag rule: if there are at least 55 rows, use the admissions value at the history date closest to target_end_date - 364 days; otherwise use the median of all admissions. Clip the prediction to a finite nonnegative number and write it to ./working/prediction.json as {\"prediction\": number}.", "rationale": "The supplied short_lag case shows a strong recent ramp: 2024-11-09 admissions are 2516, and the same interval last year moves from 2023-11-11=2776 to 2023-11-25=4387, information that pure persistence ignores. The ancestor path also shows local 4-week trend extrapolation worsened MAE, supporting a smoother prior-year transition factor rather than a raw local slope.", "title": "Damped prior-year 2-week transition for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "short_lag triggers the damped transition branch; a=2776, b=4387, g~1.58, forecast=2516*(1+0.5*(g-1))~3246, finite and between 2516 and 4387."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
