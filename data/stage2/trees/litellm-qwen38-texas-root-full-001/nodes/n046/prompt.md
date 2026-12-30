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

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "The parent's ±14-day window averaging degraded performance (n022 MAE 377 vs n010 MAE 359), suggesting the single nearest prior-year point is a more precise seasonal anchor. Reverting to nearest-point selection restores that precision. Additionally, when the ratio r=T/L is extreme (>2 or <0.5), the current season is at a very different scale than last year and the ratio extrapolates unreliably; blending with the absolute prior-year target level T provides a more stable forecast in those cases.", "implementation_instructions": "1. Read task.json and history.csv as in parent. Filter to date <= issue_date.\n2. Find d0 (last non-NaN row) and v0.\n3. target_prior = target_end_date - 1 year; d0_prior = d0 - 1 year.\n4. T = admissions of the single row nearest to target_prior (search expanding windows 7,14,21,28,35 days; tie-break to later date).\n5. L = admissions of the single row nearest to d0_prior (same window expansion).\n6. If L > 0 and T finite: r = T/L, clipped to [0.25, 4.0].\n7. If 0.5 <= r <= 2.0: prediction = max(0, v0 * r).\n8. If r > 2.0 or r < 0.5: prediction = max(0, 0.5 * v0 * r + 0.5 * T). This blends the ratio prediction with the absolute prior-year target level, reducing extrapolation risk.\n9. Fallbacks: if T missing, predict v0. If L missing or zero, predict T if available else v0. If no history, predict 0.\n10. Ensure output is finite and nonnegative.", "rationale": "n010 (single nearest point, MAE 359.05) outperformed n022 (window mean, MAE 377.46) by 18.4 MAE points across all 35 origins. The window averaging diluted the signal by mixing in less-representative observations, particularly harmful when the seasonal curve is steep (e.g., late-season flu where values change rapidly week to week).", "title": "Nearest-point prior-year ratio with extreme-ratio blend", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "T=534 (2023-11-25, 2d from target_prior 2023-11-23), L=427 (2023-11-11, 2d from d0_prior 2023-11-09), r=534/427≈1.25 which is in [0.5,2], so pure ratio branch: prediction=182*1.25≈227.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 377.4610492438671. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Smoothed multi-week prior-year ratio for Texas influenza hospital admissions.

Mechanism: Instead of using a single nearest point for the prior-year seasonal
ratio, this implementation averages all prior-year observations within a ±14-day
window around the target prior date and the d0 prior date. This reduces single-
point noise in the seasonal ratio r = T/L, yielding a more stable prediction.

Steps:
1. Read task.json and history.csv.
2. Compute target_prior = target_end_date - 1 year and d0_prior = d0 - 1 year.
3. For T: select all rows with date in [target_prior - 14d, target_prior + 14d].
   If count >= 1, set T = mean of their admissions. If count == 0, expand to
   ±21d, then ±28d; if still empty, fall back to find_nearest_row with windows
   (7, 14, 21).
4. For L: same procedure around d0_prior.
5. If L > 0 and T is finite: r = clip(T/L, 0.25, 4); prediction = max(0, v0 * r).
6. Fallbacks: if T missing, predict v0. If L missing or zero, predict T if
   available else v0. If no history, predict 0.

Rationale: In the short_lag case, both 2023-11-25 (534) and 2023-11-11 (427)
fall within 14 days of target_prior 2023-11-23. Averaging gives T=480.5 instead
of the parent's 534, producing a more conservative ratio of ~1.125 vs ~1.25.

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


def find_window_mean(df, target_date, windows=(14, 21, 28)):
    """Find the mean of all rows within expanding windows around target_date.
    Returns the mean value or None if no rows found in any window."""
    for w in windows:
        mask = (df["date"] >= target_date - pd.Timedelta(days=w)) & (
            df["date"] <= target_date + pd.Timedelta(days=w)
        )
        candidates = df[mask]
        if len(candidates) > 0:
            return float(candidates["admissions"].mean())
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

    # Compute T: mean of all rows within ±14d of (target_end_date - 1 year)
    target_prior = target_end_date - pd.DateOffset(years=1)
    T = find_window_mean(df, target_prior, windows=(14, 21, 28))

    # If window mean found nothing, fall back to nearest row
    if T is None:
        t_row = find_nearest_row(df, target_prior, windows=(7, 14, 21))
        if t_row is not None and pd.notna(t_row["admissions"]):
            T = float(t_row["admissions"])

    if d0 is None:
        # d0 is missing: predict T if finite else 0
        if T is not None and np.isfinite(T):
            prediction = max(0.0, T)
        else:
            prediction = 0.0
    else:
        # Compute L: mean of all rows within ±14d of (d0 - 1 year)
        d0_prior = d0 - pd.DateOffset(years=1)
        L = find_window_mean(df, d0_prior, windows=(14, 21, 28))

        # If window mean found nothing, fall back to nearest row
        if L is None:
            l_row = find_nearest_row(df, d0_prior, windows=(7, 14, 21))
            if l_row is not None and pd.notna(l_row["admissions"]):
                L = float(l_row["admissions"])

        if (
            v0 is not None
            and np.isfinite(v0)
            and T is not None
            and np.isfinite(T)
            and L is not None
            and np.isfinite(L)
            and L > 0
        ):
            r = T / L
            r = max(0.25, min(4.0, r))
            prediction = max(0.0, v0 * r)
        else:
            # Fallback: predict T if finite, else v0 if finite, else 0
            if T is not None and np.isfinite(T):
                prediction = max(0.0, T)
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
