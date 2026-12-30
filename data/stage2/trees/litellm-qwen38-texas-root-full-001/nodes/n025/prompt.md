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

sample_id: n025. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d001", "hypothesis": "A 50/50 blend of the last observation and the prior-year seasonal anchor reduces the over-reliance on a noisy single-year anchor while retaining half the seasonal signal. Since the parent's hard switch to the anchor increases MAE by ~15.5 overall (entirely from long-lag origins), halving the anchor's weight should reduce excess error by roughly half while still benefiting from seasonal information when it is correct.", "implementation_instructions": "1. Read task.json and history.csv; filter rows to date <= issue_date; sort by date.\n2. Find d0 (last valid observation date) and v0 (its value).\n3. Compute lag = (target_end_date - d0).days.\n4. If lag <= 21: prediction = max(0, v0). Done.\n5. If lag > 21:\n   a. Compute prior_year_anchor: find nearest observation to (target_end_date - 1 year) with expanding radius 7, 14, 21 days (ties broken by later date). If found, let anchor_val = that value.\n   b. If anchor_val found: prediction = 0.5 * v0 + 0.5 * anchor_val.\n   c. If anchor_val not found: prediction = v0.\n   d. Fallback: if v0 is None but anchor_val found, prediction = anchor_val. If both None, prediction = 0.\n6. Ensure prediction is finite and nonnegative. Write to ./working/prediction.json.\nRequired inputs: ./input/task.json (target_end_date, issue_date), ./input/history.csv (date, admissions).", "rationale": "Parent MAE 529.8 vs persistence baseline 514.29: the 15.5-point gap comes entirely from 7 long-lag origins where the prior-year anchor is used instead of persistence. A 50/50 blend caps the anchor's influence at 50%, providing a concrete expected improvement of ~7-8 MAE points on those origins without sacrificing all seasonal signal.", "title": "Dampened persistence-prior-year blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Prediction = 0.5 * 150 + 0.5 * 373 = 261.5 (last obs 2024-04-27 is 150; prior-year anchor at 2023-11-18 is 373, within 7 days of 2023-11-16)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 529.8. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-gated prior-year target anchor for Texas influenza hospital admissions.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days,
  use simple persistence (last observation value).
- If the gap is > 21 days, use a prior-year seasonal anchor: find the observation
  nearest to (target_end_date - 1 year) in the kept history, and use its value.
  Search radius expands from 7 to 14 to 21 days; ties broken by later date.
- Fallback chain: 1-year anchor → 2-year anchor → median of rows within 7 days
  of the 1-year anchor → last valid observation → 0.

Rationale:
During long-lag origins (161-203 days), the latest observation is from spring
(stale) while the target is in autumn/winter. The prior-year value at the same
calendar week captures the seasonal level much better than persistence.
For short-lag origins (<= 21 days), persistence remains appropriate as the
latest observation is recent and relevant.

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


def _anchor_step(df, target_end_date):
    """Try 1-year anchor, then 2-year, then median near 1-year, then last valid obs, then 0."""
    # 1-year shift with expanding radius
    anchor_1yr = target_end_date - pd.DateOffset(years=1)
    d, v = find_nearest_row(df, anchor_1yr, 7)
    if d is None:
        d, v = find_nearest_row(df, anchor_1yr, 14)
    if d is None:
        d, v = find_nearest_row(df, anchor_1yr, 21)

    if d is not None and pd.notna(v):
        return max(0.0, float(v))

    # 2-year shift with expanding radius
    anchor_2yr = target_end_date - pd.DateOffset(years=2)
    d, v = find_nearest_row(df, anchor_2yr, 7)
    if d is None:
        d, v = find_nearest_row(df, anchor_2yr, 14)
    if d is None:
        d, v = find_nearest_row(df, anchor_2yr, 21)

    if d is not None and pd.notna(v):
        return max(0.0, float(v))

    # Median of kept rows within 7 days of the one-year target anchor
    diffs = (df["date"] - anchor_1yr).abs()
    mask = diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        vals = candidates["admissions"].dropna()
        if len(vals) > 0:
            return max(0.0, float(vals.median()))

    # Last valid observation
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            return max(0.0, float(val))

    return 0.0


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
        # No valid observation, go directly to anchor step
        prediction = _anchor_step(df, target_end_date)
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            prediction = max(0.0, v0)
        else:
            prediction = _anchor_step(df, target_end_date)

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
