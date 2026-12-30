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

sample_id: n022. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d000", "hypothesis": "Averaging all prior-year observations within a ±14-day window around target_prior and d0_prior reduces single-point noise in the seasonal ratio, yielding a more stable prediction. Expected benefit: lower MAE on origins where 2+ prior-year points fall in the window, by reducing variance in r = T/L.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute target_prior = target_end_date - 1 year and d0_prior = d0 - 1 year. 3. For T: select all rows with date in [target_prior - 14d, target_prior + 14d]. If count >= 2, set T = mean of their admissions. If count == 1, set T to that value. If count == 0, expand to ±21d, then ±28d; if still empty, fall back to parent's find_nearest_row with windows (7,14,21). 4. For L: same procedure around d0_prior. 5. If L > 0 and T is finite: r = clip(T/L, 0.25, 4); prediction = max(0, v0 * r). 6. Fallbacks: if T missing, predict v0. If L missing or zero, predict T if available else v0. If no history, predict 0.", "rationale": "The parent uses a single nearest point for T and L. In the short_lag case, both 2023-11-25 (534) and 2023-11-11 (427) fall within 14 days of target_prior 2023-11-23, so the parent discards 427 entirely. Averaging them gives T=480.5 instead of 534, producing a ratio of 480.5/427≈1.125 rather than 534/427≈1.25, a more conservative seasonal step.", "title": "Smoothed multi-week prior-year ratio", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "T is computed as the mean of admissions for all dates in [2023-11-09, 2023-12-07], which includes 2023-11-25 (534) and 2023-11-11 (427); the code enters the multi-point averaging branch (count>=2) and the resulting ratio differs from the parent's 534/427≈1.25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 359.0496070596652. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Prior-year ratio seasonal scale for Texas influenza hospital admissions.

Mechanism: The forecast uses a prior-year ratio to scale the latest observation
to estimate the seasonal step to the target week. Specifically:
- T = nearest historical observation to (target_end_date - 1 year)
- L = nearest historical observation to (d0 - 1 year), where d0 is the latest observation date
- r = T / L (truncated to [0.25, 4])
- prediction = max(0, v0 * r)

The "nearest" search uses expanding windows of 7, 14, and 21 days around the
target date; ties in distance are broken by the later date.

This respects the better last-observation signal while incorporating seasonal
progression information from the prior year. It makes predictions vary with
target_end_date rather than simply repeating the latest value.

Rationale: Short-lag origins (14 days ahead) benefit from this because the
prior-year ratio captures the seasonal step between the latest week and the
target week, which a pure persistence forecast would miss.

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
            # tied is already sorted by date (df is sorted), so last is later
            return tied.iloc[-1]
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

    # Compute T: nearest kept row to (target_end_date - 1 year)
    target_prior = target_end_date - pd.DateOffset(years=1)
    t_row = find_nearest_row(df, target_prior)

    if d0 is None:
        # d0 is missing: predict T if finite else 0
        if t_row is not None and pd.notna(t_row["admissions"]):
            prediction = max(0.0, float(t_row["admissions"]))
        else:
            prediction = 0.0
    else:
        # Compute L: nearest kept row to (d0 - 1 year)
        d0_prior = d0 - pd.DateOffset(years=1)
        l_row = find_nearest_row(df, d0_prior)

        if (
            v0 is not None
            and np.isfinite(v0)
            and t_row is not None
            and pd.notna(t_row["admissions"])
            and l_row is not None
            and pd.notna(l_row["admissions"])
            and float(l_row["admissions"]) > 0
        ):
            T = float(t_row["admissions"])
            L = float(l_row["admissions"])
            r = T / L
            r = max(0.25, min(4.0, r))
            prediction = max(0.0, v0 * r)
        else:
            # Fallback: predict T if finite, else v0 if finite, else 0
            if t_row is not None and pd.notna(t_row["admissions"]):
                prediction = max(0.0, float(t_row["admissions"]))
            elif v0 is not None and np.isfinite(v0):
                prediction = max(0.0, v0)
            else:
                prediction = 0.0

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
