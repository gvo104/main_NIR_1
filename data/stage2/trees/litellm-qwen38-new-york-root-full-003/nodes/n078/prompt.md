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

sample_id: n078. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d000", "hypothesis": "Replacing the 2-point damped slope with a 3-point ordinary least squares regression reduces sensitivity to a single noisy week. During the 28 short-lag origins, when one of the last two weeks is an outlier (common during influenza onset or offset), the 2-point slope overreacts. A 3-point fit averages the trend over three weekly intervals, yielding a more stable slope estimate and lower MAE on origins with noisy recent data.", "implementation_instructions": "1. Read task.json and history.csv as in the parent.\n2. In the short-lag branch (gap_days <= 21):\n   a. If n >= 3: take the last 3 admissions values y1, y2, y3. Fit OLS with x = [0, 1, 2]. Compute slope = ((x1-xm)(y1-ym) + (x2-xm)(y2-ym) + (x3-xm)(y3-ym)) / ((x1-xm)^2 + (x2-xm)^2 + (x3-xm)^2) where xm=1, ym=(y1+y2+y3)/3. Predict at x=3: pred = slope*3 + (ym - slope*1).\n   b. If n == 2: use the parent's formula last + 0.4*(last - prev).\n   c. If n == 1: pred = last.\n3. Long-lag branch unchanged (seasonal analogue with sinusoid fallback).\n4. Clip to max(0, pred). Write prediction.json.\nFallback: if n < 3, degrade gracefully to 2-point or 1-point as above.", "rationale": "The parent uses last + 0.4*(last - prev), which is equivalent to a 2-point slope with fixed damping. For the short_lag case the last three values are 7, 15, 55. The 2-point slope is 40 (very large), while the 3-point OLS slope is 24 (more moderate). This shows the 2-point method is more sensitive to the most recent jump, which may or may not represent the true weekly trend.", "title": "3-point OLS regression for short-lag trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Short-lag branch (gap=14<=21). 3-point OLS on (7,15,55): slope=24, intercept=1.67, pred at x=3 is approximately 73.7, which differs from parent's 71.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 306.4057142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped momentum for short-lag origins, with seasonal analogue fallback for long lag.

Mechanism:
1. Read task.json to get target_end_date. Read history.csv, sort by date.
2. If n < 1, predict 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 21 (short-lag branch):
   a. If n >= 2: pred = last + 0.4 * (last - prev), where last = admissions.iloc[-1],
      prev = admissions.iloc[-2]. This captures weekly momentum during ramp-up or
      decline phases that pure persistence discards.
   b. If n == 1: pred = float(admissions.iloc[-1]) (persistence fallback).
5. If gap_days > 21 (long-lag branch): find the observation closest to
   (target_end_date - 365 days) within ±21 days; if found use that value,
   else fall back to the two-harmonic sinusoid model.
6. Clip to max(0, pred).
7. Write prediction.json.

Rationale: During influenza ramp-up and decline phases, the slope between the
last two weekly observations captures momentum that pure persistence ignores.
The 0.4 damping factor prevents over-extrapolation while still adjusting for
the recent trend direction. For the 28 short-lag origins (gap=14 days), this
should reduce MAE compared to the parent's pure persistence approach.

Deviation from parent: The only change is in the short-lag branch (gap_days <= 21),
replacing pure persistence with a damped linear extrapolation when at least
two observations are available.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, admissions, target_end_date):
    """Two-harmonic sinusoid model as ultimate fallback when no seasonal analogue exists."""
    n = len(dates)
    doy = dates.dt.dayofyear.values.astype(float)
    y = admissions.values.astype(float)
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
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n < 1:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 21:
            # Short-lag branch: damped linear trend
            if n >= 2:
                last = float(df["admissions"].iloc[-1])
                prev = float(df["admissions"].iloc[-2])
                pred = last + 0.4 * (last - prev)
            else:
                # n == 1: persistence fallback
                pred = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: seasonal analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                pred = float(df["admissions"].values[idx])
            else:
                # No seasonal match within ±21 days; fall back to sinusoid
                pred = sinusoid_fallback(df["date"], df["admissions"], target_end_date)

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
