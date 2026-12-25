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

sample_id: n076. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d000", "hypothesis": "The parent applies a 1-week ratio (val_a/val_b where val_b is 7 days before target_ly) to predict a 2-week-ahead target. Matching the ratio span to the actual 14-day gap (using val at target_ly - 14) better captures the cumulative seasonal change over the prediction horizon, reducing systematic under-prediction during growth phases.", "implementation_instructions": "1. Read task.json and history.csv as in parent. Retain rows with date <= min(issue_date, target_end_date). 2. Compute lag_days = (target_end_date - max_date).days. 3. If lag_days <= 28 (short-lag branch): compute target_ly = target_end_date - 364 days. Compute ratio_span = lag_days (i.e., 14 for the standard short-lag case). Find val_a at date == target_ly and val_b at date == (target_ly - ratio_span days). If both exist and val_b > 0: pred = last_obs * (val_a / val_b). Fallback: if either date is missing or val_b == 0, use persistence (last_obs). 4. Long-lag branch unchanged from parent. 5. Ensure finite nonnegative output.", "rationale": "In the fixed short-lag case, the last observation (2024-11-09, 142 admissions) is 14 days before the target (2024-11-23). The parent computes ratio = 459/360 = 1.275 (1-week span), yielding 181. The correct 2-week span ratio is 459/231 = 1.987, yielding 282. The season is in rapid growth (30,30,70,130,89,142), so the 1-week ratio undershoots the expected 2-week change.", "title": "Lag-matched seasonal ratio for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "prediction equals 142 * (459/231) which is approximately 282.1, not the parent's 142*(459/360)=181.0"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 502.7513488356575. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal week-over-week ratio adjustment for short-lag origins, with
same-week-last-year anchor for long-lag origins.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort, and retain rows with
   date <= min(issue_date, target_end_date).
2. Compute lag_days = target_end_date - max(retained dates).
3. If lag_days <= 28 (short-lag seasonal ratio branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. Search retained history for val_a (date == target_ly) and
      val_b (date == target_ly - 7 days).
   c. If both exist and val_b > 0: pred = last_obs * (val_a / val_b).
   d. Fallback: if either date is missing or val_b == 0, use persistence
      (last_obs).
4. If lag_days > 28 (long-lag seasonal anchor branch, same as parent):
   a. Compute target_ly = target_end_date - 364 days.
   b. If any retained row has date exactly equal to target_ly, write the
      median of its admissions.
   c. If no exact date, collect retained rows within ±14 days of target_ly
      and write their median.
   d. If that set is empty, write the admission value of the retained row
      closest to target_ly.

Applicability: For short-lag origins (14-day gap), the last observation is
close to the target but may be in a growth/decay phase. The seasonal ratio
from last year's same calendar position captures the typical week-over-week
change expected at that time of year, improving over pure persistence.

Deviation from parent: The parent uses pure persistence for lag_days <= 28.
This implementation multiplies the last observation by the year-over-year
week-over-week ratio at the same calendar position, capturing seasonal
acceleration/deceleration. The long-lag branch is unchanged from the parent.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no rows remain ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Compute lag_days ---
    max_date = df["date"].iloc[-1]
    lag_days = (target_end_date - max_date).days

    last_obs = float(df["admissions"].iloc[-1])

    if lag_days <= 28:
        # --- Short-lag seasonal ratio branch ---
        target_ly = target_end_date - pd.Timedelta(days=364)
        target_ly_prev = target_ly - pd.Timedelta(days=7)

        # Search for exact date matches
        val_a = None  # admissions at target_ly
        val_b = None  # admissions at target_ly - 7 days

        mask_a = df["date"] == target_ly
        if mask_a.any():
            val_a = float(df.loc[mask_a, "admissions"].iloc[0])

        mask_b = df["date"] == target_ly_prev
        if mask_b.any():
            val_b = float(df.loc[mask_b, "admissions"].iloc[0])

        if val_a is not None and val_b is not None and val_b > 0:
            pred = last_obs * (val_a / val_b)
        else:
            # Fallback: persistence
            pred = last_obs
    else:
        # --- Long-lag seasonal anchor branch (same as parent) ---
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Check for exact date match first
        exact_mask = df["date"] == target_ly
        exact_rows = df[exact_mask]

        if len(exact_rows) >= 1:
            pred = float(exact_rows["admissions"].median())
        else:
            # Collect rows within ±14 days of target_ly
            window_start = target_ly - pd.Timedelta(days=14)
            window_end = target_ly + pd.Timedelta(days=14)
            mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            in_window = df[mask]

            if len(in_window) >= 1:
                pred = float(in_window["admissions"].median())
            else:
                # Fallback: single closest observation to target_ly
                diffs = (df["date"] - target_ly).abs()
                idx = diffs.idxmin()
                pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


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
