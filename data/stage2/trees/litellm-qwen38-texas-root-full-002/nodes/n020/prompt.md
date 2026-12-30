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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "The ±14-day windowing in the parent introduced noise by averaging over overlapping windows that are only 14 days apart for short-lag origins, breaking the natural persistence property. Reverting to single nearest prior-year data points restores cleaner seasonal signal and better approximates persistence for the 28 short-lag origins, expected to recover the ~20 MAE lost relative to n003.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date, filter to date <= target_end_date. 2. If df empty, prediction=0. 3. Compute target_ref = target_end_date - 365 days. Find the single row in df with date closest to target_ref (within ±14 days). If none within ±14, expand to ±28. If still none, use overall median of df. Call this target_anchor. 4. Compute recent_ref = last_date - 365 days. Find the single row in df with date closest to recent_ref (within ±14 days). If none within ±14, expand to ±28. If still none, use median of rows in the first 52 rows. Call this recent_anchor. 5. ratio = latest_admission / recent_anchor. If recent_anchor == 0, ratio = 1.0. Clip ratio to [0.1, 5.0]. 6. prediction = max(0, target_anchor * ratio). 7. Write to ./working/prediction.json. Required inputs: ./input/task.json, ./input/history.csv. Fallback for zero denominators: ratio=1.0. Fallback for missing prior-year data: use overall median.", "rationale": "n003 (single-point seasonal ratio) achieved MAE 360.65 while n009 (windowed, the parent) achieved 380.23 — a 20-point regression. The windowing merged two nearby seasonal anchors into a noisier ratio, degrading performance across both lag regimes.", "title": "Single-point seasonal ratio (revert windowing)", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "prediction > 182 (last observation) because prior-year target anchor (534 on 2023-11-25) exceeds prior-year recent anchor (427 on 2023-11-11), so the seasonal ratio scales the current level upward, yielding approximately 534*(182/427) ≈ 228."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 380.2322735154522. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Windowed multi-point seasonal ratio for weekly Texas influenza hospital
admissions forecasting.

Mechanism:
- Compute target_ref = target_end_date - 365 days (try 364, 366 if no rows
  within ±14 days of that date).
- Compute recent_ref = last_date - 365 days (try 364, 366 similarly).
- target_window = all history rows within ±14 days of target_ref.
- recent_window = all history rows within ±14 days of recent_ref.
- target_value = mean(target_window.admissions) if non-empty, else 28-day
  median fallback around target_end_date - 365.
- ratio = latest_admission / mean(recent_window.admissions), clipped to
  [0.1, 5.0]; if recent_window is empty or mean is 0, ratio = 1.0.
- prediction = max(0, target_value * ratio).

Applicability:
- Works for both short-lag and long-lag forecast origins.
- Averaging over a ±14-day window around each anchor date reduces sensitivity
  to single-week anomalies and produces a more robust seasonal level estimate,
  particularly when the seasonal peak is broad (as in Texas influenza where
  admissions span multiple weeks near the peak).

No material deviations from the plan.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows <= target_end_date (safety; dates should already comply)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Step 3: Find target_ref by trying offsets 365, 364, 366
        # Use the first offset that yields a non-empty ±14-day window
        target_window = pd.DataFrame()
        for offset in (365, 364, 366):
            candidate = target_end_date - pd.Timedelta(days=offset)
            window = df[
                (df["date"] >= candidate - pd.Timedelta(days=14))
                & (df["date"] <= candidate + pd.Timedelta(days=14))
            ]
            if not window.empty:
                target_window = window
                break

        # Step 3 (continued): Find recent_ref by trying offsets 365, 364, 366
        recent_window = pd.DataFrame()
        for offset in (365, 364, 366):
            candidate = last_date - pd.Timedelta(days=offset)
            window = df[
                (df["date"] >= candidate - pd.Timedelta(days=14))
                & (df["date"] <= candidate + pd.Timedelta(days=14))
            ]
            if not window.empty:
                recent_window = window
                break

        # Step 5 & 9: Determine target_value
        if not target_window.empty:
            target_value = float(target_window["admissions"].mean())
        else:
            # Fallback: 28-day median around target_end_date - 365
            ref_date = target_end_date - pd.Timedelta(days=365)
            fallback_window = df[
                (df["date"] >= ref_date - pd.Timedelta(days=28))
                & (df["date"] <= ref_date + pd.Timedelta(days=28))
            ]
            if not fallback_window.empty:
                target_value = float(fallback_window["admissions"].median())
            else:
                target_value = float(df["admissions"].median())

        # Steps 6 & 7: Compute ratio
        if not recent_window.empty:
            recent_mean = float(recent_window["admissions"].mean())
            if recent_mean > 0:
                ratio = latest_admission / recent_mean
                ratio = float(np.clip(ratio, 0.1, 5.0))
            else:
                ratio = 1.0
        else:
            ratio = 1.0

        # Step 8: Compute prediction
        prediction = target_value * ratio

        # Step 10: Clip to nonnegative
        prediction = max(0.0, float(prediction))

    # Step 11: Write output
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
