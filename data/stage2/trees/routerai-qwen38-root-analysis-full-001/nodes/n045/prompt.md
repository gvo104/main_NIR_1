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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d001", "hypothesis": "For long-lag origins (7 of 35, gaps 161-203 days), blending the prior-year seasonal anchor with the last observation at 50/50 hedges between year-over-year level shifts and seasonal shape. The last observation carries information about the current season's magnitude that a pure prior-year lookup discards. Expected reduction in absolute error on the 7 long-lag origins when the current season's level differs from last year's.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter to date <= min(issue_date, target_end_date), finite admissions, sort by date. 2. If n == 0, write 0.0. 3. Compute lag_days = (target_end_date - last_date).days. 4. If lag_days <= 120: use persistence (pred = last_val), same as parent. 5. If lag_days > 120: compute target_52w_ago = target_end_date - 364 days. Find the observation nearest to target_52w_ago within 14 days (same nearest_value logic as parent). If found, set seasonal_anchor to that value and pred = 0.5 * seasonal_anchor + 0.5 * last_val. If not found, set pred = last_val (fallback). 6. Clamp pred to max(0, pred). Ensure finite. Write round(pred, 2) to ./working/prediction.json. Fallback: if seasonal_anchor or last_val is non-finite, use 0.0.", "rationale": "The long_lag fixed input shows the last observation (2024-04-27, value 2337) is from spring while the target is mid-November. The prior-year anchor (2023-11-18, value 3422) captures the seasonal level but ignores that the 2023-24 season may have a different overall magnitude than 2022-23. The parent uses only 3422, discarding the 2337 signal entirely.", "title": "Blended seasonal-persistence for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "seasonal_anchor = 3422 (from 2023-11-18, exact match to target_52w_ago), last_val = 2337. pred = 0.5*3422 + 0.5*2337 = 2879.5. Branch: prediction < 3422 (strictly less than the parent's pure seasonal output) and > 2337."}}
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
"""
Lead-time-aware persistence/seasonal switch for weekly US influenza hospital
admissions forecasting.

Mechanism:
  1. Read task.json and history.csv. Parse dates and admissions.
  2. Filter to rows with finite admissions and date <= min(issue_date, target_end_date).
  3. Sort by date. If no rows remain, write 0.0.
  4. Compute lag_days = (target_end_date - last_date).days.
  5. If lag_days <= 120: use persistence (last observation value).
  6. If lag_days > 120: use the observation nearest to (target_end_date - 364 days),
     within a 14-day window. If no such observation exists, fall back to persistence.
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale:
  For short lags (<= 120 days), the last observation is fresh and the seasonal
  context is similar, so persistence is appropriate. For long lags (> 120 days),
  the last observation is from a different season (e.g., spring data predicting
  fall/winter), so a calendar-seasonal anchor (prior year same date) is more
  appropriate. This avoids the cross-season mismatch that Holt-Winters or naive
  persistence would introduce over long horizons.

Deviation from parent: The parent uses Holt-Winters for n >= 104 regardless of
lag, which can extrapolate poorly over long horizons (up to ~29 steps). This
implementation uses a simple, deterministic rule that switches between persistence
and seasonal naive based on the calendar gap to the target date, matching the
planner direction n009-d001.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap=14):
    """Return the value of the observation closest to target_date within max_gap days, else None."""
    if len(dates) == 0:
        return None
    diffs = [abs((d - target_date).days) for d in dates]
    min_diff = min(diffs)
    if min_diff > max_gap:
        return None
    idx = diffs.index(min_diff)
    return float(values[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter: date <= min(issue_date, target_end_date) and finite admissions
    cutoff = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )
    df = df[df["date"] <= cutoff]
    df = df[np.isfinite(df["admissions"])]
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].tolist()
    last_date = dates[-1]
    last_val = float(values[-1])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 120:
        pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0
    else:
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_52w_ago, max_gap=14)
        if tp is not None:
            pred = tp
        else:
            pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0

    # Final safety: ensure finite and non-negative
    if not np.isfinite(pred) or pred < 0:
        pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0

    pred = max(0.0, float(pred))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(pred, 2)}, f)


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
