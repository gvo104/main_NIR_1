# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n086. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d000", "hypothesis": "Averaging prior-year admissions over a ±7-day window around each ratio component reduces single-week noise in the ratio estimate, improving short-lag accuracy when individual weeks are noisy relative to the underlying trend.", "implementation_instructions": "Modify the short-lag branch (lag_days <= 28) of the parent. Steps: 1) Compute target_prev = target_end_date - 364 days and base_prev = last_obs_date - 364 days as before. 2) Instead of find_nearest_date returning a single index, collect all history dates within 7 days of target_prev and average their admissions to get target_y_smooth. Do the same for base_prev to get base_y_smooth. 3) If at least one value exists in each window and base_y_smooth > 0: ratio = target_y_smooth / base_y_smooth, clip to [0.25, 4.0], pred = last_y * ratio. 4) Fallback: if either window is empty, fall back to the parent's single-nearest-date logic. If base_y_smooth == 0, pred = last_y. 5) Long-lag branch and all I/O handling unchanged. Required inputs: history.csv (date, admissions), task.json (target_end_date). Deterministic, no new packages needed.", "rationale": "In the short_lag case, the prior-year pair is 2023-11-25 (178) and 2023-11-11 (88), giving ratio ≈ 2.02. Flu admissions can swing sharply week-to-week (e.g., 88→178 in two weeks), so a single-observation ratio is high-variance. Smoothing over nearby weeks stabilizes the ratio without changing the core mechanism.", "title": "Window-smoothed seasonal ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Ratio branch is taken: both prior-year windows are non-empty, base_y_smooth > 0, so prediction = 55 * clipped_ratio where clipped_ratio is in [0.25, 4.0] and prediction > 0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 333.86994023773514. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag seasonal-ratio persistence for weekly NY influenza hospital admissions.

Mechanism:
1. Compute lag_days = (target_end_date - last_obs_date).days
2. If lag_days <= 28 (short-lag branch):
   - target_prev = target_end_date - 364 days (52-week calendar shift)
   - last_prev = last_date - 364 days
   - Find nearest history date to target_prev within 28 days -> target_y
   - Find nearest history date to last_prev within 28 days -> base_y
   - Ties in nearest-date selection choose the earlier date
   - If both exist and base_y > 0: ratio = target_y / base_y, clipped to [0.25, 4.0]
     pred = last_y * ratio
   - Else: pred = last_y (persistence fallback)
3. If lag_days > 28 (long-lag branch):
   - Use empirical seasonal analogue (nearest to target_end_date - 365 days within 21 days)
   - Fallback to sinusoid if no close analogue
4. Clip to max(0, pred)

Rationale: For the 28 origins with a 14-day lag, the last released week is the
strongest level signal, but persistence discards the prior-year week-to-week
change. When the prior-year growth ratio is stable, scaling the last observation
by that ratio captures seasonal dynamics that pure persistence ignores.

Deviation from parent: The short-lag branch now uses a seasonal ratio
(target prior-year value / last prior-year value) to scale the last observation.
The long-lag branch and all input/output handling are unchanged.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_date(dates, target_date, max_days=28):
    """Find the index of the nearest date to target_date within max_days.
    Ties choose the earlier date. Returns None if no date within max_days."""
    diffs = (dates - target_date).dt.days.values
    abs_days = np.abs(diffs)
    min_abs = np.min(abs_days)
    if min_abs > max_days:
        return None
    # Find all indices with minimum absolute difference
    mask = abs_days == min_abs
    candidates = np.where(mask)[0]
    # Since dates are sorted ascending, earlier date = smaller index
    return int(candidates[0])


def sinusoid_fallback(dates, y, target_end_date, n):
    """Sinusoid method used as fallback when no close analogue exists."""
    doy = dates.dt.dayofyear.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
                np.sin(4 * np.pi * doy / 365.25),
                np.cos(4 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
                np.sin(4 * np.pi * target_doy / 365.25),
                np.cos(4 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    elif n >= 52:
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    else:
        # For very short histories, use nearest observation to same week last year
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_y = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: seasonal-ratio persistence
            target_prev = target_end_date - pd.Timedelta(days=364)
            last_prev = last_obs_date - pd.Timedelta(days=364)

            idx_target = find_nearest_date(df["date"], target_prev, max_days=28)
            idx_base = find_nearest_date(df["date"], last_prev, max_days=28)

            if idx_target is not None and idx_base is not None:
                target_y = float(df["admissions"].iloc[idx_target])
                base_y = float(df["admissions"].iloc[idx_base])
                if base_y > 0:
                    ratio = target_y / base_y
                    ratio = min(max(ratio, 0.25), 4.0)
                    pred = last_y * ratio
                else:
                    pred = last_y
            else:
                pred = last_y
        else:
            # Long-lag: use empirical seasonal analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            idx = int(np.argmin(abs_days))
            min_abs_days = int(abs_days[idx])

            if min_abs_days <= 21:
                pred = float(df["admissions"].values[idx])
            else:
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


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
