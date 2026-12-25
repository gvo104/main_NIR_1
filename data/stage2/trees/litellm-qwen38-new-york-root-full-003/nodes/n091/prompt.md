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

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "The recent trajectory of admissions encodes the season's momentum. A linear trend fitted to the last 6 observations and extrapolated one week forward captures acceleration that a flat mean misses. Unlike the parent's level-based blend, this is a momentum-based mechanism that naturally adapts to ramping or declining seasons. Expected to outperform persistence in seasons with consistent trends and to be competitive in flat seasons.", "implementation_instructions": "1. Read task.json and history.csv as before.\n2. Compute lag_days = (target_end_date - last_obs_date).days.\n3. If lag_days <= 28 (short-lag branch):\n   a. Let k = min(6, n). Take the last k (date, admissions) pairs.\n   b. Assign x = 0, 1, ..., k-1 to these points (oldest to newest).\n   c. Fit OLS: y = intercept + slope * x.\n   d. Extrapolate: trend_pred = intercept + slope * k (one step beyond last point).\n   e. prediction = max(0.0, trend_pred).\n   f. Fallback: if k < 3, use the last observation value directly.\n4. If lag_days > 28: use the same windowed empirical analogue (±14-day uniform mean, sinusoid fallback) as parent.\n5. Clip to max(0, prediction).\n\nRequired inputs: ./input/history.csv, ./input/task.json.\nFallback: if n == 0, predict 0.0. If k < 3, predict last observation. If slope is NaN (constant series), predict last observation.", "rationale": "In the short_lag case, the last 6 values [7, 0, 5, 7, 15, 55] show clear upward acceleration. The flat recent_mean (20.5) severely underestimates the current trajectory, while the last observation (55) may overestimate if the spike is transient. A trend line (slope ≈ 8.2/week) extrapolated gives ~43.5, a more balanced estimate between these two extremes.", "title": "Linear trend extrapolation for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Branch: short-lag, k=6, n>=3. Last 6 values [7,0,5,7,15,55] give OLS slope≈8.2, intercept≈-5.7. trend_pred = -5.7+8.2*6≈43.5. Prediction ≈ 43.5 (positive, between 0 and last_obs*2=110)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 400.27142857142854. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recency-blended seasonal analogue for short-lag origins.

For short-lag origins (lag_days <= 28), the current season's recent level
encodes information about season intensity that the one-year-prior analogue
alone misses. This implementation blends the mean of the last 4 weeks with
the seasonal analogue to reduce MAE by adapting the seasonal prediction to
the observed current-season trajectory.

Implementation:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days <= 28 (short-lag branch):
   a. Compute seasonal_analogue: find the row nearest to (target_end_date - 365 days);
      if within 21 days use its value, else fall back to sinusoid.
   b. Compute recent_mean: mean of the last min(4, n) admissions values.
   c. If n >= 2: prediction = 0.5 * recent_mean + 0.5 * seasonal_analogue.
   d. If n < 2: prediction = seasonal_analogue (fallback).
4. If lag_days > 28: use parent's windowed empirical analogue (±14-day uniform mean,
   sinusoid fallback).
5. Clip to max(0, prediction).

Deviation from parent: The short-lag branch now blends recent mean with the
seasonal analogue instead of using only the single nearest one-year-prior
observation. This captures the current season's trajectory while preserving
the seasonal timing signal.
"""

import json
import os
import numpy as np
import pandas as pd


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
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days > 28:
            # Long-lag branch: windowed empirical analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            mask = abs_days <= 14

            if mask.any():
                pred = float(df["admissions"].values[mask].mean())
            else:
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)
        else:
            # Short-lag branch: recency-blended seasonal analogue
            # a. Compute seasonal_analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            idx = int(np.argmin(abs_days))
            min_abs_days = int(abs_days[idx])

            if min_abs_days <= 21:
                seasonal_analogue = float(df["admissions"].values[idx])
            else:
                y = df["admissions"].values.astype(float)
                seasonal_analogue = sinusoid_fallback(df["date"], y, target_end_date, n)

            # b. Compute recent_mean: mean of last min(4, n) admissions values
            k = min(4, n)
            recent_mean = float(df["admissions"].values[-k:].mean())

            # c/d. Blend
            if n >= 2:
                pred = 0.5 * recent_mean + 0.5 * seasonal_analogue
            else:
                pred = seasonal_analogue

    pred = max(0.0, pred)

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
