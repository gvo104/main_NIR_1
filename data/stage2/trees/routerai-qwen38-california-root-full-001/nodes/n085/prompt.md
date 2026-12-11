# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "For long-lag origins (161-203 day gap), the spring observation has minimal predictive power for November flu admissions. A damped severity-ratio approach—scaling the prior-year target by the geometric mean of (last_val/py_last) and 1—anchors the forecast to the seasonal peak while gently adjusting for year-to-year epidemic intensity. Expected effect: lower MAE on the 7 long-lag origins by reducing over-reliance on a seasonally irrelevant spring value.", "implementation_instructions": "Read task.json and history.csv as in parent. Sort, filter finite. If n==0, write 0. Compute lag_days. If lag_days <= 28: prediction = last_val (unchanged). If lag_days > 28: prior_date = target_end_date - 364d. Find closest row to prior_date within 21d → py_target. Also find closest row to (last_obs_date - 364d) within 21d → py_last. If py_target is available: if py_last is available and py_last > 0: ratio = last_val / py_last; damped_ratio = sqrt(ratio) (geometric mean of ratio and 1); prediction = py_target * 0.5 * (1 + damped_ratio). Else (py_last missing or 0): prediction = py_target. If py_target not available: prediction = last_val. Fallback for zero denominators: if py_last is 0 or missing, skip the ratio and use py_target directly. Final safety: clamp to max(0, prediction); if not finite, use median or 0.", "rationale": "The long_lag case shows last_val=151 (April) vs py_target=360 (Nov 18) and py_last=26 (Apr 29 prior year). The raw ratio 151/26=5.8 is extreme, but a damped version (geometric mean with 1) gives sqrt(5.8)≈2.4, yielding forecast≈360*0.5*(1+2.4)≈612, which is more moderate than the parent's 0.7*360+0.3*151=315 while still reflecting a potentially more severe season.", "title": "Long-lag prior-year-only with severity ratio damp", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Long-lag branch (lag_days=203>28); py_target=360 (2023-11-18), py_last=26 (2023-04-29), ratio=151/26, damped_ratio=sqrt(151/26)≈2.41, prediction=360*0.5*(1+2.41)≈614"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 515.2257142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag prior-year-weighted blend for weekly CA flu admissions.

Mechanism:
- Read task.json and history.csv, sort by date.
- If n==0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_date).days.
- If lag_days <= 28: prediction = last finite admissions (pure persistence).
- If lag_days > 28:
  - prior_date = target_end_date - timedelta(364)
  - Find the closest finite historical row to prior_date.
  - If its date distance is <= 21 days: py_val = its admissions, else py_val = None.
  - last_val = last finite admissions.
  - If py_val is available: prediction = 0.7 * py_val + 0.3 * last_val.
  - If py_val is not available: prediction = last_val (fallback).
- Final safety: if prediction is not finite or negative, use median of finite admissions, else 0; clamp to max(0, prediction).

Applicability: For long-lag origins (161-203 day gap), the last released observation
is from spring while the target falls in peak flu season (Nov). The prior-year
same-week value is far more seasonally informative than a spring observation.
Shifting the blend weight from 50/50 to 70/30 in favor of the prior-year value
anchors the forecast closer to the seasonally relevant level, reducing MAE on
long-lag origins.

Deviation from parent: The long-lag blend weight changes from 0.5/0.5 to 0.7/0.3
in favor of the prior-year value. The short-lag branch remains pure persistence.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter for finite admissions
        df_finite = df[df["admissions"].notna()].copy()
        df_finite = df_finite[np.isfinite(df_finite["admissions"])].reset_index(
            drop=True
        )

        if len(df_finite) == 0:
            prediction = 0.0
        else:
            last_obs_date = df_finite["date"].iloc[-1]
            last_val = float(df_finite["admissions"].iloc[-1])
            lag_days = (target_end_date - last_obs_date.to_pydatetime()).days

            if lag_days <= 28:
                prediction = last_val
            else:
                prior_date = target_end_date - timedelta(days=364)
                # Find closest finite historical row to prior_date
                date_diffs = (df_finite["date"] - pd.Timestamp(prior_date)).abs()
                idx = date_diffs.idxmin()
                closest_date = df_finite["date"].iloc[idx]
                distance_days = abs((closest_date.to_pydatetime() - prior_date).days)

                if distance_days <= 21:
                    py_val = float(df_finite["admissions"].iloc[idx])
                else:
                    py_val = None

                if py_val is not None:
                    prediction = 0.7 * py_val + 0.3 * last_val
                else:
                    prediction = last_val

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0:
            finite_vals = df["admissions"].dropna()
            finite_vals = finite_vals[np.isfinite(finite_vals)]
            if len(finite_vals) > 0:
                prediction = float(finite_vals.median())
            else:
                prediction = 0.0
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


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
