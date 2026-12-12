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

sample_id: n082. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d000", "hypothesis": "The parent's 0.8*last + 0.2*py_target treats the prior-year value as a fixed level offset. A seasonal ratio (current/prior-year) captures whether this season is running above or below last year's pace, which is more informative for the target week. Damping with the last value at 50/50 controls ratio noise. Expected: modest MAE reduction on short-lag origins where the current season is consistently offset from last year.", "implementation_instructions": "Read task.json and history.csv, sort by date. If n==0 or no finite admissions, write 0. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28 (short-lag): (1) Compute prior_target = target_end_date - 364 days. (2) Find the closest finite historical row to prior_target within 14 days; if none, fall back to parent formula (0.8*last + 0.2*last if no py available). Let py_target = that row's admissions. (3) For each of the last 8 finite observations, compute its prior-year counterpart date (obs_date - 364 days). Find the closest finite historical row to that counterpart within 14 days. If found and its admissions > 0, record ratio = obs_admissions / counterpart_admissions. (4) If at least 2 valid ratios exist: median_ratio = median of ratios, ratio_forecast = median_ratio * py_target. prediction = 0.5 * ratio_forecast + 0.5 * last_val. (5) If fewer than 2 valid ratios: fall back to parent: prediction = 0.8 * last_val + 0.2 * py_target. If no py_target at all: prediction = last_val. If lag_days > 28 (long-lag): unchanged from parent (0.5*py + 0.5*last with 21-day tolerance). Final safety: clamp to max(0, prediction); if not finite, use median of finite admissions or 0.", "rationale": "In the short_lag case, 2024-11-09 (142) vs 2023-11-11 (231) gives ratio 0.615, meaning this season runs at ~62% of last year. The pure ratio forecast would be 0.615*459≈282, while the parent gives 0.8*142+0.2*459=205.4. The damped ratio (0.5*282+0.5*142≈212) sits between them and encodes the relative seasonal pace rather than a fixed offset.", "title": "Short-lag damped seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "At least 2 valid ratio pairs exist (e.g., 2024-11-09/2023-11-11 = 142/231). The median ratio is < 1.0, so ratio_forecast < py_target (459). Prediction = 0.5*ratio_forecast + 0.5*142, which is > 142 (last_val) and < 459. Specifically prediction > 200 (parent gives 205.4; damped ratio gives ~212)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
