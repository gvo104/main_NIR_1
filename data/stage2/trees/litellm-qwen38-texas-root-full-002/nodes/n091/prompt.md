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

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "For gap>90 origins, the latest week can be off the seasonal peak; long_lag declines from 339 to 150. Using the mean of the last six released weeks as the current-season level, instead of only the latest week, should give a more stable ratio to the prior-year same phase and reduce error on the seven long-lag origins while leaving short-lag behavior unchanged.", "implementation_instructions": "Read task.json and history.csv; sort by date and keep rows with date <= issue_date and <= target_end_date. Empty -> 0; one row -> its value. Compute last_date and latest. If gap=(target_end_date-last_date).days >90: target_anchor=nearest admissions to target_end_date-365d within +/-14d else +/-28d else overall median; recent_anchor=nearest admissions to last_date-365d within +/-14d else +/-28d else median; current_level=mean(admissions of the last min(6,len(df)) rows); if recent_anchor>0 ratio=clip(current_level/recent_anchor,0.1,5) else ratio=1; prediction=max(0,target_anchor*ratio). Otherwise use the parent seasonal-ratio routine unchanged: ratio=clip(latest/recent_anchor,0.1,5) if recent_anchor>0 else 1, prediction=max(0,target_anchor*ratio). Fallbacks: if an anchor is missing use the expanding-window/median rule; if recent_anchor<=0 set ratio=1; if fewer than six rows are available use all available rows for current_level; if any value is nonfinite output 0. Write one finite nonnegative number to ./working/prediction.json.", "rationale": "long_lag recent rows show a waning spring level: 2024-04-27=150 after 339,301,247,208,190; the parent uses only 150 in the ratio, whereas the six-week mean 239.17 better represents the observed current season.", "title": "Long-lag recent-season mean ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "gap=203 selects the long-lag branch; forecast = 373*clip(((339+301+247+208+190+150)/6)/110,0.1,5), approximately 810.99."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 360.4262987889885. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal-ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- For ALL origins (both gap_days <= 30 and gap_days > 30), use the same
  seasonal-ratio routine:
    target_anchor = nearest observation to (target_end_date - 365 days),
      expanding search window from ±14 to ±28 days, else overall median.
    recent_anchor = nearest observation to (last_date - 365 days),
      expanding search window from ±14 to ±28 days, else overall median.
    ratio = latest_admission / recent_anchor, clipped to [0.1, 5.0]
      (if recent_anchor <= 0, ratio = 1.0)
    prediction = max(0, target_anchor * ratio)

Deviations from parent:
The parent used weighted persistence (0.5*last + 0.3*second_last + 0.2*third_last)
for gap_days <= 30. Per direction n021-d000, this is replaced with the same
seasonal-ratio routine used in the long branch. The rationale is that prior-year
seasonal shape combined with current level should outperform simple persistence
for the 28 14-day-lag origins, leveraging seasonal phase information.

Fallbacks:
- Empty history -> 0
- One row -> that row's value
- Missing anchors after expansion -> overall median
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_admission(df, ref_date, max_days=14):
    """Find the admission value of the row closest to ref_date within max_days.
    Returns None if no row falls within the window."""
    mask = (df["date"] >= ref_date - pd.Timedelta(days=max_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=max_days)
    )
    subset = df[mask]
    if subset.empty:
        return None
    distances = (subset["date"] - ref_date).abs()
    idx = distances.idxmin()
    return float(df.loc[idx, "admissions"])


def seasonal_ratio_forecast(df, target_end_date, last_date, latest_admission):
    """Compute seasonal-ratio forecast using prior-year anchors."""
    # Find target_anchor: nearest to target_end_date - 365
    target_ref = target_end_date - pd.Timedelta(days=365)
    target_anchor = find_nearest_admission(df, target_ref, max_days=14)
    if target_anchor is None:
        target_anchor = find_nearest_admission(df, target_ref, max_days=28)
    if target_anchor is None:
        target_anchor = float(df["admissions"].median())

    # Find recent_anchor: nearest to last_date - 365
    recent_ref = last_date - pd.Timedelta(days=365)
    recent_anchor = find_nearest_admission(df, recent_ref, max_days=14)
    if recent_anchor is None:
        recent_anchor = find_nearest_admission(df, recent_ref, max_days=28)
    if recent_anchor is None:
        recent_anchor = float(df["admissions"].median())

    # Compute ratio
    if recent_anchor > 0:
        ratio = latest_admission / recent_anchor
        ratio = float(np.clip(ratio, 0.1, 5.0))
    else:
        ratio = 1.0

    return max(0.0, target_anchor * ratio)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: filter to rows <= target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    elif len(df) == 1:
        # Fallback: single observation regardless of gap
        prediction = float(df["admissions"].iloc[0])
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Both short-lag and long-lag use the same seasonal-ratio routine
        prediction = seasonal_ratio_forecast(
            df, target_end_date, last_date, latest_admission
        )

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
