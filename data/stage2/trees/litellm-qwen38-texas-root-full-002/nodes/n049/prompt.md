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

sample_id: n049. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d001", "hypothesis": "For very long lags, the last available observation may not be from the target season, so full current/prior-year ratio scaling can overstate the target; shrinking the long-lag ratio 50% toward 1 should reduce overforecasting on the 7 long-lag origins while preserving relative-season signal.", "implementation_instructions": "Patch only the long-lag branch (target_lag_days > 28) of the parent program. Use the same deterministic input loading and 7-day nearest-date lookup. If no rows remain, write prediction 0. For long-lag, find py_target at target_end_date - 365 days and py_last at last_date - 365 days. If py_target is missing, fallback to the median of the last min(12, len(df)) admissions. If py_target exists but py_last is missing or py_last == 0, prediction = py_target. If py_target exists, py_last > 0, and last_value > 0, compute ratio = last_value / py_last, clip ratio to [0.5, 2.0], and set prediction = py_target * (1 + ratio) / 2. If last_value == 0, use prediction = py_target to avoid forcing a zero seasonal level. Clip to nonnegative and write ./working/prediction.json. Preserve the parent interface and intended scaled-prior-year method.", "rationale": "The supplied long_lag case has last observation 2024-04-27=150, prior-year last anchor 2023-04-29=110, and prior-year target 2023-11-18=373; full parent scaling gives about 508.6, while ancestor n010's prior-year long-lag approach had lower aggregate MAE (339.18 vs 358.08).", "title": "Long-lag ratio shrinkage", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "long_lag enters the long-lag branch, ratio 150/110=1.3636 is inside the clip band, and 50/50 shrinkage outputs 373*(1+150/110)/2, approx. 440.8."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 358.0834416461314. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Current-season scaled prior-year for long lag, seasonal ratio for short lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short-lag):
  (1) Compute anchor_last = last_date - 365 days. Find the row in df whose
      date is closest to anchor_last within 7 days; call its value py_last.
  (2) Compute anchor_target = target_end_date - 365 days. Find the row in df
      whose date is closest to anchor_target within 7 days; call its value py_target.
  (3) If both py_last and py_target are found and py_last > 0:
      prediction = py_target * (last_value / py_last).
  (4) Fallback: if either prior-year observation is not found within 7 days,
      or py_last == 0, use prediction = last_value (persistence).

- If the gap exceeds 28 days (long-lag):
  (1) Compute anchor_target = target_end_date - 365 days. Find the row in df
      whose date is closest to anchor_target within 7 days; call its value py_target.
  (2) Compute anchor_last = last_date - 365 days. Find the row in df whose
      date is closest to anchor_last within 7 days; call its value py_last.
  (3) If py_target is not None:
      - If py_last is not None and py_last > 0:
          prediction = py_target * (last_value / py_last)
      - Else (py_last is None or py_last == 0):
          prediction = py_target (fallback to raw prior-year)
  (4) If py_target is None:
      prediction = median of last min(12, len(df)) values.

- Output is clipped to be nonnegative.

Applicability: For long-lag origins (where the last observation is more than
28 days before the target), the current season's relative strength versus the
prior year is observable from the last available data. Scaling the prior-year
target by the ratio of current to prior-year at the last observation date
improves accuracy when the current season is running above or below last
year's trajectory.

Deviation from parent: The long-lag branch now uses seasonal ratio scaling
(py_target * last_value / py_last) instead of the raw prior-year value, per
planner direction n010-d001. This captures the current season's relative
strength even when the observation gap is large.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the admissions value from the row closest to anchor_date within max_days.
    Ties broken by earlier date. Returns None if no row within max_days."""
    if len(df) == 0:
        return None
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short-lag: seasonal ratio scaling
            anchor_last = last_date - timedelta(days=365)
            anchor_target = target_end_date - timedelta(days=365)

            py_last = find_nearest_value(df, anchor_last, max_days=7)
            py_target = find_nearest_value(df, anchor_target, max_days=7)

            if py_last is not None and py_target is not None and py_last > 0:
                prediction = py_target * (last_value / py_last)
            else:
                # Fallback: persistence
                prediction = last_value
        else:
            # Long-lag: current-season scaled prior-year
            anchor_target = target_end_date - timedelta(days=365)
            anchor_last = last_date - timedelta(days=365)

            py_target = find_nearest_value(df, anchor_target, max_days=7)
            py_last = find_nearest_value(df, anchor_last, max_days=7)

            if py_target is not None:
                if py_last is not None and py_last > 0:
                    prediction = py_target * (last_value / py_last)
                else:
                    # Fallback to raw prior-year
                    prediction = py_target
            else:
                # Fallback: median of last min(12, len(df)) values
                n = min(12, len(df))
                prediction = df["admissions"].iloc[-n:].median()

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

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
