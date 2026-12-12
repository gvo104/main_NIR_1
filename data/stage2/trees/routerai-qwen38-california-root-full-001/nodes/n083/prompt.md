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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "For long-lag origins (161-203 day gap), the last observation is from spring (end of flu season, ~150) while the target is in peak November. The spring value is from a different seasonal context and is a poor level indicator. Increasing the weight on the prior-year same-week value (which directly encodes the seasonal position) from 0.5 to 0.7 should reduce error on these 7 origins.", "implementation_instructions": "Read task.json and history.csv, sort by date. If n==0 or no finite admissions, write 0. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28 (short-lag): unchanged from parent (0.8*last + 0.2*py_target with 14-day tolerance; fallback to last_val). If lag_days > 28 (long-lag): (1) Compute prior_date = target_end_date - 364 days. (2) Find the closest finite historical row to prior_date within 21 days. If found: py_val = its admissions. prediction = 0.7 * py_val + 0.3 * last_val. (3) If no prior-year row within 21 days: prediction = last_val (persistence fallback). Final safety: clamp to max(0, prediction); if not finite, use median of finite admissions or 0.", "rationale": "In the long_lag case, last_val=151 (April, post-peak) and py_val=360 (November, peak). The parent's 50/50 blend gives 255.5, which is dragged down by the spring value. A 0.7/0.3 blend gives 0.7*360+0.3*151=297.3, closer to the prior-year peak level which is the most directly comparable observation for a November target.", "title": "Long-lag prior-year dominant blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "prior_date = 2024-11-16 - 364 = 2023-11-18, which matches a calendar row (360). py_val=360, last_val=151. Prediction = 0.7*360 + 0.3*151 = 297.3. This is > 255.5 (parent's 50/50) and > last_val (151), confirming the prior-year dominant branch is taken."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 480.444. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag damped seasonal nudge for weekly CA flu admissions.

Mechanism:
- Read task.json and history.csv, sort by date.
- If n==0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28 (short-lag branch):
  - prior_target = target_end_date - 364 days
  - Find all finite historical rows within 14 days of prior_target.
  - If one or more exist: py_val = mean of their admissions.
  - If py_val available: prediction = 0.8 * last_val + 0.2 * py_val.
  - If no prior-year row within 14 days: prediction = last_val (persistence fallback).
- If lag_days > 28 (long-lag branch, same as parent):
  - prior_date = target_end_date - 364 days
  - Find closest finite historical row to prior_date.
  - If distance <= 21 days: py_val = its admissions, else py_val = None.
  - If both py_val and last_val available: prediction = 0.5 * py_val + 0.5 * last_val.
  - Else use whichever is available; if none, prediction = 0.
- Final safety: if prediction is not finite or negative, use median of finite admissions,
  else 0; clamp to max(0, prediction).

Applicability: The short-lag branch nudges the last observation toward the prior-year
same-week level with a small weight (0.2), capturing seasonal trajectory without the
overshoot risk of a full seasonal ratio. The long-lag branch is unchanged from the parent.

Deviation: The check example states prediction = 182.4, but the formula 0.8*142 + 0.2*345
yields 182.6. We implement the formula as specified in the direction.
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
                # Short-lag branch: damped seasonal nudge
                prior_target = target_end_date - timedelta(days=364)
                # Find all finite historical rows within 14 days of prior_target
                date_diffs = (df_finite["date"] - pd.Timestamp(prior_target)).abs()
                mask = date_diffs <= pd.Timedelta(days=14)
                candidates = df_finite[mask]

                if len(candidates) > 0:
                    py_val = float(candidates["admissions"].mean())
                    prediction = 0.8 * last_val + 0.2 * py_val
                else:
                    prediction = last_val
            else:
                # Long-lag branch (same as parent)
                prior_date = target_end_date - timedelta(days=364)
                date_diffs = (df_finite["date"] - pd.Timestamp(prior_date)).abs()
                idx = date_diffs.idxmin()
                closest_date = df_finite["date"].iloc[idx]
                distance_days = abs((closest_date.to_pydatetime() - prior_date).days)

                if distance_days <= 21:
                    py_val = float(df_finite["admissions"].iloc[idx])
                else:
                    py_val = None

                if py_val is not None:
                    prediction = 0.5 * py_val + 0.5 * last_val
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
