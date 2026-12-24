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

sample_id: n025. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d001", "hypothesis": "The parent's ratio-based scaling (factor up to 1.5x) overshoots on long-lag origins because spring intensity differences do not fully persist to the November target. A fixed 0.7/0.3 weighted blend of the 52-week seasonal anchor and the naive latest value is more robust and should reduce the 7 long-lag origins' contribution to MAE.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute target_lag_days = (target_end_date - latest_date).days. 3. If target_lag_days > 105: compute seasonal_val using the parent's 52-week anchor logic (exact match, nearest within 7 days, median in 48-56 week window, fallback to latest_val). prediction = 0.7 * seasonal_val + 0.3 * latest_val. 4. If target_lag_days <= 105: use the short-lag trend from direction 1. 5. Clip to >= 0 and write prediction.json. Fallback for missing seasonal anchor: if seasonal_val is None, prediction = latest_val.", "rationale": "The parent (MAE 6428.6) is worse than the naive baseline (MAE 6332.7). Since 28/35 origins use the identical short-lag branch, the entire degradation comes from the 7 long-lag origins where the ratio scaling amplifies the spring-vs-November intensity mismatch.", "title": "Conservative long-lag seasonal blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "prediction = 0.7 * 3422 + 0.3 * 2337 = 3096.5 (approximately 3096 or 3097), which is between the seasonal anchor (3422) and the naive latest (2337)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6428.557142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag prior-year trajectory scaled by current same-date level.

Mechanism: For multi-month target lags (target_lag_days > 105), the 52-week
prior target week provides the correct seasonal phase, but the raw prior-year
value discards the observed current-season intensity. This implementation
scales the seasonal anchor by a damped ratio of the latest observation to
the prior-year same-date value, improving long-lag MAE when the current
season is clearly higher or lower than the prior season.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. If empty, prediction = 0.
4. Compute seasonal_val: exact target_end_date - 52 weeks, else nearest within 7 days,
   else median in [target-56w, target-48w], else latest_val.
5. Compute target_lag_days = (target_end_date - latest_date).days.
6. If target_lag_days > 105:
   a. prior_date = latest_date - 52 weeks.
   b. prior_val = exact match or nearest within 7 days of prior_date.
   c. If prior_val is finite and > 0: ratio = latest_val / prior_val; else ratio = 1.
   d. factor = 1 + 0.5 * min(1, max(-1, ratio - 1)).
   e. prediction = seasonal_val * factor.
7. If target_lag_days <= 105: prediction = latest_val.
8. Clip to >= 0 and write prediction.json.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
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
                seasonal_val = latest_val

        # Compute target lag in days
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days > 105:
            # Long-lag branch: scale by current-season intensity
            prior_date = latest_date - timedelta(weeks=52)
            prior_val = find_value_near_date(df, prior_date, max_days=7)

            if prior_val is not None and np.isfinite(prior_val) and prior_val > 0:
                ratio = latest_val / prior_val
            else:
                ratio = 1.0

            # Damped factor: 1 + 0.5 * clamp(ratio - 1, -1, 1)
            factor = 1.0 + 0.5 * min(1.0, max(-1.0, ratio - 1.0))
            prediction = seasonal_val * factor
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
