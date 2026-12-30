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

sample_id: n053. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d001", "hypothesis": "When the most recent week shows a strong positive change (>30% over the prior week) and the lag to target is at most 21 days, adding 25% of the week-over-week increase to the persistence forecast captures seasonal onset acceleration and reduces MAE on the 28 short-lag origins.", "implementation_instructions": "Read task.json and history.csv as before. Identify d0/v0 (last valid observation) and d1/v1 (second-to-last valid observation). Compute lag = (target_end_date - d0).days. If lag <= 21 and v1 is not None and v1 > 0: compute change = v0 - v1; if change/v1 > 0.3, set prediction = v0 + 0.25 * change. Otherwise set prediction = v0. If lag > 21, set prediction = v0 (no adjustment for long-lag origins). If fewer than 2 valid observations, prediction = v0 or 0. Fallback: if v0 is None, predict 0. Clamp to max(0, prediction). Write to ./working/prediction.json.", "rationale": "In the short_lag case the last three published values are 63, 95, 182 showing accelerating growth typical of flu season ramp-up; pure persistence at 182 may underestimate the target week during this phase, while the n001 3-week average (MAE 672.89) shows that mixing older values broadly is harmful but a targeted forward extrapolation of only the most recent increment is a different mechanism.", "title": "Upward momentum adjustment for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "With last=182 and prev=95, change=87, ratio=87/95=0.916>0.3, so forecast = 182 + 0.25*87 = 203.75 (vs. 182 for pure persistence)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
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
