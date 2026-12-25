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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "The fixed 0.6 damping factor is too conservative when the recent trend is strongly consistent (all consecutive differences same sign), causing under-prediction during coherent epidemic phases. Scaling damping up to 0.8 for fully consistent trends and down to 0.3 for fully mixed trends improves tracking of momentum without over-extrapolating during noisy phases.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute gap_days. If gap_days <= 21 and n >= 3: (a) Take last k = min(4, n) observations. (b) Compute OLS slope b as in parent. (c) Compute consecutive differences: diffs[i] = y[i+1] - y[i] for i=0..k-2. (d) Compute consistency: if all diffs > 0, consistency = 1.0; if all diffs < 0, consistency = 1.0; otherwise consistency = (number of same-sign diffs) / (k-1). (e) Set damping = 0.3 + 0.5 * consistency (range [0.3, 0.8]). (f) pred = recent[-1] + damping * gap_weeks * b. 3. If gap_days > 21: use parent's seasonal analogue logic unchanged. 4. Fallback: if n < 3, use persistence. If gap_weeks < 0.5, use persistence. 5. Clip to max(0, pred). Write to ./working/prediction.json.", "rationale": "In the short_lag fixed input, the last 4 values (5,7,15,55) have differences +2,+8,+40—all positive, indicating a consistent rising trend. The parent applies 0.6 damping uniformly, yielding ~74. A consistent trend suggests the slope is reliable and should be less damped, pushing the forecast higher to better match the accelerating epidemic.", "title": "Adaptive damping based on trend direction consistency", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Last 4 values (5,7,15,55) have all-positive differences, so consistency=1.0, damping=0.8. Prediction = 55 + 0.8*2.0*15.8 ≈ 80.3, which is strictly greater than the parent's 55 + 0.6*2.0*15.8 ≈ 74.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 247.9577142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Horizon-corrected damped trend extrapolation for short lag, with seasonal analogue fallback for long lag.

Mechanism:
1. Compute gap_days = (target_end_date - last_obs_date).days
2. If gap_days <= 21 and n >= 3: take the last k = min(4, n) observations.
   Fit OLS regression y = a + b*x where x = [0, 1, ..., k-1].
   Compute gap_weeks = gap_days / 7.0.
   Prediction = recent[-1] + 0.6 * gap_weeks * b.
   The damping factor 0.6 prevents over-extrapolation while the horizon
   correction (gap_weeks) ensures the trend is projected over the actual
   forecast distance, not just one weekly step.
3. If gap_days > 21: find the observation closest to (target_end_date - 365 days)
   within ±21 days. If found, use that value. If not found, fall back to the
   sinusoid model.
4. If n < 3 (and gap_days <= 21), fall back to persistence (last observed value).
5. If gap_weeks < 0.5, use persistence as a safety fallback.
6. Clip prediction to max(0, pred).

Deviation from parent: The parent used a fixed 0.6-week extrapolation regardless
of the actual gap to target_end_date. This version scales the trend projection
by the true number of weeks between the last observation and the target date,
better tracking epidemic momentum over the actual forecast horizon.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, admissions, target_end_date):
    """Sinusoid model as ultimate fallback when no seasonal analogue exists."""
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
            if n < 3:
                # Fallback to persistence
                pred = float(df["admissions"].iloc[-1])
            else:
                # Horizon-corrected damped linear trend on last k observations
                k = min(4, n)
                recent = df["admissions"].values[-k:].astype(float)
                x = np.arange(k, dtype=float)

                # OLS: y = a + b*x
                x_mean = x.mean()
                y_mean = recent.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (recent - y_mean))

                if Sxx == 0:
                    b = 0.0
                else:
                    b = Sxy / Sxx

                gap_weeks = gap_days / 7.0

                if gap_weeks < 0.5:
                    # Safety fallback: if the gap is very small, use persistence
                    pred = float(recent[-1])
                else:
                    pred = float(recent[-1] + 0.6 * gap_weeks * b)
        else:
            # Seasonal analogue: find observation closest to target_end_date - 365 days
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
