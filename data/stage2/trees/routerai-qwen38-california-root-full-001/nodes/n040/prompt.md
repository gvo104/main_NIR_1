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

sample_id: n040. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d000", "hypothesis": "For short-lag origins (14-day gap), the last observation captures the current epidemic level but discards seasonal trajectory. A small nudge toward the prior-year same-week value (weight 0.2 on prior-year) should reduce MAE when the epidemic is in a ramp phase and the prior-year level is in the same directional band as the current trend, without the overshoot risk of a full seasonal-ratio.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: (1) Compute prior_target = target_end_date - 364 days. (2) Find all finite historical rows within 14 days of prior_target. If one or more exist, set py_val = mean of their admissions. (3) If py_val is available: prediction = 0.8 * last_val + 0.2 * py_val. (4) If no prior-year row within 14 days: prediction = last_val (fallback to pure persistence). If lag_days > 28: keep the parent's long-lag logic unchanged (0.5 * py_val + 0.5 * last_val with the same 21-day tolerance). Final safety: if prediction is not finite or negative, use median of finite admissions, else 0; clamp to max(0, prediction).", "rationale": "In the short_lag fixed input, admissions ramp from 30 (Oct 5) to 142 (Nov 9) over five weeks, while the prior-year same-week window shows 231 (Nov 11) and 459 (Nov 25). Pure persistence at 142 ignores that the prior-year curve was already at 231–459 by mid-to-late November, suggesting the 2024 target week (Nov 23) is likely above 142. A 0.8/0.2 blend nudges upward conservatively.", "title": "Short-lag damped seasonal nudge", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Branch: lag_days=14 ≤ 28, prior-year rows within 14d of 2023-11-18 exist (2023-11-11 and 2023-11-25 both 7d away), so py_val = (231+459)/2 = 345. Prediction = 0.8*142 + 0.2*345 = 182.4, which is strictly greater than last_val 142 and less than py_val 345."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 517.5857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag damped seasonal blend for weekly CA flu admissions.

Mechanism:
- Read task.json and history.csv, sort by date.
- If n==0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_date).days.
- If lag_days <= 28: prediction = last finite admissions.
- If lag_days > 28:
  - prior_date = target_end_date - timedelta(364)
  - Find the closest finite historical row to prior_date.
  - If its date distance is <= 21 days: py_val = its admissions, else py_val = None.
  - last_val = last finite admissions.
  - If both py_val and last_val are available: prediction = 0.5 * py_val + 0.5 * last_val.
  - Else use whichever is available.
  - If none, prediction = 0.
- No division is used, so no zero-denominator case is possible.
- If prediction is not finite, use the median of finite admissions, else 0, then max(0).

Applicability: Designed to improve on the parent's long-lag branch which uses only
the prior-year same-week value. The 50/50 blend bounds the error between pure
seasonal persistence and pure current-level persistence, which should reduce
MAE for the long-lag origins where the last released observation is from spring
and the target is in late fall/winter.

Deviation: The short-lag branch is simplified from the parent's seasonal-ratio
approach to simple last-observation persistence, as specified by the direction.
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
