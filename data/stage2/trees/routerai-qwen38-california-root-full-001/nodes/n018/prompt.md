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

sample_id: n018. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d000", "hypothesis": "The 28 lag-14 origins dominate MAE. Compared with persistence (525.77) and the 3-week slope (541.11), the parent's seasonal-ratio short forecast (589.21) is worse, so the latest released admissions are the safer short-horizon level signal. Use the last observation for lag_days <= 28 and keep the parent's prior-year seasonal rule for the seven 161-203 day gaps.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv, sort by date. If n==0 or no finite admissions, write 0. Otherwise compute lag_days=(target_end_date-last_date).days. If lag_days<=28: prediction=last finite admissions. Else: prior_date=target_end_date-timedelta(364); select the closest finite historical row; if its date distance is <=21 days, prediction=that admissions, otherwise prediction=mean of finite admissions in the last min(4,n) rows, or 0 if none. If prediction is not finite, use the median of finite admissions, else 0, then max(0). Write {'prediction': float(prediction)}. No learned model is used; the program is deterministic and O(n).", "rationale": "The fixed short_lag case has a current recent path ending 2024-11-09=142 while the prior-year target is 2023-11-25=459; the parent's 4-week-mean seasonal ratio discards the latest value's weight and can overstate in this level regime. The aggregate score already shows persistence outperforming the parent.", "title": "Short-lag latest-value persistence with seasonal long-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09"], "expected": "lag_days=14 selects the short branch, so the output equals the last released observation 2024-11-09 admissions=142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 589.2107832167442. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal-ratio short-lag forecast for weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag regime):
  (a) Compute prior_target_date = target_end_date - 364 days.
  (b) Find the observation closest to prior_target_date; if it is more than
      14 days away, fall back to current_recent_mean.
  (c) current_recent_mean = mean of the last min(4, n) observations.
  (d) Find the observation closest to (prior_target_date - 28 days); call its
      date the anchor. Compute py_recent_mean as the mean of all observations
      within ±14 days of that anchor date.
  (e) If py_target > 0 and py_recent_mean > 0:
         seasonal_ratio = py_target / py_recent_mean
         prediction = current_recent_mean * seasonal_ratio
      Otherwise fall back to current_recent_mean.
- If lag_days > 28 (long-lag / seasonal gap):
  Use the observation closest to (target_end_date - 364 days).
  Fallback: overall median.

Applicability: Designed to improve on OLS slope extrapolation in the short-lag
regime by anchoring the forecast to the prior-year epidemic shape. The seasonal
ratio captures whether the flu season is ramping up, peaking, or declining,
which a 3-point linear trend cannot distinguish from noise.

Deviation note: The ±14-day window for py_recent_mean is centered on the actual
observation date closest to (prior_target_date - 28 days), not on the computed
date itself. This guarantees at least one observation in the window.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # --- Short-lag: seasonal-ratio approach ---

            # (a) prior_target_date
            prior_target_date = target_end_date - timedelta(days=364)

            # (b) Find observation closest to prior_target_date
            date_diffs = (df["date"] - pd.Timestamp(prior_target_date)).abs()
            idx_py_target = date_diffs.idxmin()
            py_target_date = df["date"].iloc[idx_py_target]
            py_target = float(df["admissions"].iloc[idx_py_target])

            # Check proximity: must be within 14 days
            if (py_target_date - pd.Timestamp(prior_target_date)).days > 14:
                # Fall through to fallback
                prediction = float(df["admissions"].iloc[-min(4, n) :].mean())
            else:
                # (c) current_recent_mean
                current_recent_mean = float(df["admissions"].iloc[-min(4, n) :].mean())

                # (d) Find py_recent_anchor
                py_recent_target_date = prior_target_date - timedelta(days=28)
                date_diffs2 = (df["date"] - pd.Timestamp(py_recent_target_date)).abs()
                idx_py_recent = date_diffs2.idxmin()
                py_recent_anchor_date = df["date"].iloc[idx_py_recent]

                # All observations within ±14 days of the anchor date
                mask = (df["date"] - py_recent_anchor_date).abs() <= pd.Timedelta(
                    days=14
                )
                py_recent_values = df["admissions"].loc[mask].values
                py_recent_mean = (
                    float(py_recent_values.mean()) if len(py_recent_values) > 0 else 0.0
                )

                # (e) Compute prediction via seasonal ratio
                if py_target > 0 and py_recent_mean > 0:
                    seasonal_ratio = py_target / py_recent_mean
                    prediction = current_recent_mean * seasonal_ratio
                else:
                    # (f) Fallback
                    prediction = current_recent_mean

            prediction = max(0.0, prediction)

        else:
            # --- Long-lag: prior-year same-week ---
            target_prior_year = target_end_date - timedelta(days=364)
            date_diffs = (df["date"] - pd.Timestamp(target_prior_year)).abs()
            idx = date_diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median()) if n > 0 else 0.0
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
