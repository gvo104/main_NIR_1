# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "The 50/50 blend with prior-year anchor increases MAE on the 7 long-lag origins because the 2024 flu season is milder than 2023, making the anchor systematically too high. Removing the blend and using pure persistence everywhere should recover the 514.29 baseline seen in n004.", "implementation_instructions": "Read task.json for target_end_date and issue_date. Read history.csv, filter to dates <= issue_date, sort by date. Find the last row with a non-NaN admissions value (v0). If no valid row exists, predict 0. Otherwise predict max(0, v0). No seasonal anchor or blend logic is needed. Fallback: if history is empty or all values are NaN, predict 0.0. Write {\"prediction\": value} to ./working/prediction.json.", "rationale": "The parent's MAE (518.81) is 4.52 points worse than n004 (514.29). Since 28 of 35 origins use identical persistence logic in both, the entire regression is attributable to the 7 long-lag origins where the blend is applied, confirming the anchor adds error rather than reducing it.", "title": "Pure persistence for all lags", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-06", "2024-04-27"], "expected": "Prediction equals 150.0 (the last published observation on 2024-04-27), not the parent's 0.5*150+0.5*373=261.5 blend."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 518.8142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Dampened persistence-prior-year blend for Texas influenza hospital admissions.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days,
  use simple persistence (last observation value).
- If the gap is > 21 days, compute a 50/50 blend of the last observation (v0)
  and the prior-year seasonal anchor (nearest observation to target_end_date - 1 year,
  with expanding search radius 7, 14, 21 days; ties broken by later date).
- If the prior-year anchor is not found, fall back to persistence (v0).
- If v0 is None but anchor is found, use the anchor value.
- If neither is available, predict 0.

Rationale:
The parent's hard switch to the prior-year anchor for long-lag origins increases MAE
by ~15.5 points (entirely from long-lag origins where the anchor is less reliable).
A 50/50 blend caps the anchor's influence at 50%, reducing excess error by roughly
half while still benefiting from seasonal information when it is correct.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, anchor_date, max_days):
    """Find the row in df nearest to anchor_date within max_days.
    Ties broken by later date. Returns (date, value) or (None, None)."""
    if len(df) == 0:
        return None, None

    diffs = (df["date"] - anchor_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]

    if len(candidates) == 0:
        return None, None

    min_diff = (candidates["date"] - anchor_date).abs().min()
    tied = candidates[(candidates["date"] - anchor_date).abs() == min_diff]

    # Tie: pick later date
    best = tied.sort_values("date", ascending=False).iloc[0]
    return best["date"], best["admissions"]


def find_prior_year_anchor(df, target_end_date):
    """Find the prior-year seasonal anchor with expanding radius.
    Returns the value or None if not found."""
    anchor_1yr = target_end_date - pd.DateOffset(years=1)

    for radius in (7, 14, 21):
        d, v = find_nearest_row(df, anchor_1yr, radius)
        if d is not None and pd.notna(v):
            return float(v)

    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Find d0/v0: latest non-missing row
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        # No valid observation at all; try anchor as fallback
        anchor_val = find_prior_year_anchor(df, target_end_date)
        if anchor_val is not None:
            prediction = anchor_val
        else:
            prediction = 0.0
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            # Short lag: simple persistence
            prediction = max(0.0, v0)
        else:
            # Long lag: 50/50 blend of last observation and prior-year anchor
            anchor_val = find_prior_year_anchor(df, target_end_date)
            if anchor_val is not None:
                prediction = 0.5 * v0 + 0.5 * anchor_val
            else:
                # No anchor found: fall back to persistence
                prediction = v0

    # Ensure finite nonnegative
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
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
