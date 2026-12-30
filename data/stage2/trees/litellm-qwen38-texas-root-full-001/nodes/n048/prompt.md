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

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "The 2-year-prior ratio adds noise rather than signal. For origins where 2-year data is available, the 2-year ratio often differs substantially from the 1-year ratio (different seasonal patterns year-to-year), and averaging them pulls the estimate away from the better 1-year signal. Removing the 2-year offset should recover the n010-level performance (~359 MAE vs current 479.8).", "implementation_instructions": "1. Load task.json and history.csv as in parent. 2. Find d0 (latest date <= issue_date) and v0. 3. Compute target_y = target_end_date - 1 year. Find T_1 = nearest row to target_y (windows 7,14,21 days). 4. Compute d0_y = d0 - 1 year. Find L_1 = nearest row to d0_y (same windows). 5. If both found and L_1 > 0: r = T_1/L_1, clip r to [0.25, 4.0], prediction = max(0, v0 * r). 6. Fallback if T_1 found but L_1 missing or zero: prediction = max(0, T_1). 7. Fallback if neither found: prediction = max(0, v0). 8. If no history: prediction = 0. 9. Ensure finite nonnegative output. Write to ./working/prediction.json.", "rationale": "Ancestor n010 (single-year ratio) achieved MAE 359.05, but the parent n023 (multi-year averaging) regressed to 479.80. The 2-year offset requires data from d0-2yr, which is only available when d0 >= 2024-10-01 given history starts 2022-10-01. For origins where it is available, the 2-year ratio introduces a noisy estimate that degrades the average.", "title": "Single-year seasonal ratio (remove 2-year averaging)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "d0=2024-11-09 (v0=182), T_1=534 at 2023-11-25, L_1=427 at 2023-11-11. r=534/427≈1.251. prediction≈182*1.251≈227.6, finite and positive."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 479.80280796246683. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal ratio averaging for Texas influenza hospital admissions.

Mechanism: For each year_offset in [1, 2]:
- Compute target_y = target_end_date - year_offset years
- Compute d0_y = d0 - year_offset years
- Find T_y = nearest row to target_y (windows 7, 14, 21)
- Find L_y = nearest row to d0_y (same windows)
- If both found and L_y > 0, compute r_y = T_y / L_y

Collect all valid r_y values. If count >= 1: r_avg = mean of valid r_y values.
Clip r_avg to [0.25, 4]. prediction = max(0, v0 * r_avg).

Fallbacks: if no valid ratio from any year, fall back to parent's single-year logic
(use T_1 directly if available, else v0, else 0). If no history, predict 0.

Rationale: Averaging ratios from up to 2 prior years provides a more robust
estimate of the year-over-year seasonal shape, reducing the impact of any
single year's atypical pattern. This is especially beneficial on long-lag
origins where the ratio is large and a single year's noise is amplified by the level.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, windows=(7, 14, 21)):
    """Find the nearest row to target_date, expanding window if needed.
    Ties broken by later date. Returns the row (as a Series) or None."""
    for w in windows:
        mask = (df["date"] >= target_date - pd.Timedelta(days=w)) & (
            df["date"] <= target_date + pd.Timedelta(days=w)
        )
        candidates = df[mask]
        if len(candidates) > 0:
            distances = (candidates["date"] - target_date).abs()
            min_dist = distances.min()
            tied = candidates[distances == min_dist]
            return tied.iloc[-1]
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Find latest non-missing row (d0, v0)
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Multi-year seasonal ratio averaging
    ratios = []
    t_1_row = None  # Store T_1 for fallback

    for year_offset in [1, 2]:
        target_y = target_end_date - pd.DateOffset(years=year_offset)
        d0_y = d0 - pd.DateOffset(years=year_offset)

        t_row = find_nearest_row(df, target_y)
        l_row = find_nearest_row(df, d0_y)

        if year_offset == 1:
            t_1_row = t_row

        if (
            t_row is not None
            and pd.notna(t_row["admissions"])
            and l_row is not None
            and pd.notna(l_row["admissions"])
            and float(l_row["admissions"]) > 0
        ):
            T = float(t_row["admissions"])
            L = float(l_row["admissions"])
            r = T / L
            ratios.append(r)

    if len(ratios) >= 1:
        r_avg = float(np.mean(ratios))
        r_avg = max(0.25, min(4.0, r_avg))
        prediction = max(0.0, v0 * r_avg)
    else:
        # Fallback: if T_1 available but L_1 missing, use T_1 directly
        if t_1_row is not None and pd.notna(t_1_row["admissions"]):
            prediction = max(0.0, float(t_1_row["admissions"]))
        elif v0 is not None and np.isfinite(v0):
            prediction = max(0.0, v0)
        else:
            prediction = 0.0

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
