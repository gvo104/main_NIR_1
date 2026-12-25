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

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "At 14-day lags, prior-year growth between the latest released week and the 52-week target is a released seasonal signal that the parent's latest-value persistence discards. Applying that capped growth rate to the current latest value should reduce under-forecasting during seasonal ramps and lower MAE on the 28 short-lag origins.", "implementation_instructions": "Read task.json and history.csv; parse dates; keep rows with date <= issue_date and finite admissions. If empty, write 0. Compute latest_date and latest_val. target_lag_days=(target_end_date-latest_date).days. For target_lag_days<=105: find seasonal_target at target_end_date-52 weeks and prior_latest at latest_date-52 weeks, using exact date or nearest within 7 days. If both exist and prior_latest>0, ratio=seasonal_target/prior_latest, cap ratio to [0.5,2.0], prediction=latest_val*ratio. If prior_latest is missing or zero, or seasonal_target is missing, fall back to latest_val. For target_lag_days>105, retain the parent long branch: find seasonal_val at target_end_date-52 weeks (exact or nearest 7 days), else median in [target-56w,target-48w], else latest; prediction=0.7*seasonal_val+0.3*latest_val if seasonal_val exists else latest_val. No learned parameters are used, so all inputs are released history. Clip to >=0, replace nonfinite values with latest_val or 0 if no data, and write prediction.json.", "rationale": "The supplied short_lag case releases 2024-11-09=2516, 2023-11-11=2776, and 2023-11-25=4387, giving a prior-year 14-day growth factor of about 1.58 that the parent's naive short-lag branch ignores.", "title": "Short-lag prior-year growth ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "target_lag_days=14 takes the short branch; the prior ratio 4387/2776 is inside the cap, so prediction=2516*4387/2776, about 3976.1, finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6260.0. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Conservative long-lag seasonal blend.

Mechanism: For multi-month target lags (target_lag_days > 105), the 52-week
prior target week provides the correct seasonal phase, but the raw prior-year
value may not fully reflect the current season's intensity. Instead of the
parent's ratio-based scaling (which overshoots when spring intensity
differences do not persist to November), this implementation uses a fixed
0.7/0.3 weighted blend of the seasonal anchor and the naive latest value.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. If empty, prediction = 0.
4. Compute seasonal_val: exact target_end_date - 52 weeks, else nearest within 7 days,
   else median in [target-56w, target-48w], else latest_val.
5. Compute target_lag_days = (target_end_date - latest_date).days.
6. If target_lag_days > 105:
   prediction = 0.7 * seasonal_val + 0.3 * latest_val
   (If seasonal_val is None, prediction = latest_val.)
7. If target_lag_days <= 105: prediction = latest_val.
8. Clip to >= 0 and write prediction.json.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly. The short-lag
branch (target_lag_days <= 105) uses the naive latest value, consistent
with the parent's short-lag behavior.
"""

import json
import os
from datetime import timedelta

import pandas as pd
import numpy as np


def find_value_near_date(df, target_date, max_days=7):
    """Find admissions value at exact date or nearest within max_days."""
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])
    day_diff = (df["date"] - target_date).dt.days.abs()
    candidates = df[day_diff <= max_days]
    if not candidates.empty:
        best_idx = day_diff[candidates.index].idxmin()
        return float(df.loc[best_idx, "admissions"])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()

    if df.empty:
        prediction = 0.0
    else:
        # Latest observation
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"].idxmax(), "admissions"])

        # Compute seasonal_val (52-week anchor)
        anchor_date = target_end_date - timedelta(weeks=52)
        seasonal_val = find_value_near_date(df, anchor_date, max_days=7)

        if seasonal_val is None:
            # Median of rows between target - 56 weeks and target - 48 weeks
            lower = target_end_date - timedelta(weeks=56)
            upper = target_end_date - timedelta(weeks=48)
            window = df[(df["date"] >= lower) & (df["date"] <= upper)]
            if not window.empty:
                seasonal_val = float(window["admissions"].median())
            else:
                seasonal_val = None

        # Compute target lag in days
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days > 105:
            # Long-lag branch: conservative blend
            if seasonal_val is not None:
                prediction = 0.7 * seasonal_val + 0.3 * latest_val
            else:
                prediction = latest_val
        else:
            # Short-lag branch: use latest observation
            prediction = latest_val

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        if not df.empty:
            prediction = float(df.loc[df["date"].idxmax(), "admissions"])
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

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
