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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "Scaling the last observation by the ratio of last year's target-week value to last year's value at the same relative position as the last observation will improve short-lag forecasts when the season is ramping up or down, because it projects the current level forward using last year's intra-season shape rather than assuming flat persistence over 14 days.", "implementation_instructions": "1. Read task.json for target_end_date. Read history.csv, sort by date. 2. If n < 1, predict 0. 3. Compute gap_days = (target_end_date - last_obs_date).days. 4. If gap_days > 21: use pure seasonal analogue (closest obs to target-365 within ±21 days; if none, sinusoid fallback as in parent). 5. If gap_days <= 21: (a) Compute last_obs_date and last_obs_value. (b) Find obs_a: closest observation to (last_obs_date - 365 days) within ±14 days. (c) Find obs_b: closest observation to (target_end_date - 365 days) within ±14 days. (d) If both found and obs_a_value > 0: ratio = obs_b_value / obs_a_value; pred = last_obs_value * ratio. (e) If either not found or obs_a_value == 0: pred = last_obs_value (pure persistence fallback). 6. Clip to max(0, pred). Write prediction.json.", "rationale": "In the short_lag case, recent values show a clear upward trend (7, 0, 5, 7, 15, 55) while last year progressed from 88 (Nov 11) to 178 (Nov 25), a ratio of ~2x. Pure persistence (55) ignores this seasonal acceleration and likely under-predicts the target week.", "title": "Seasonal-ratio adjusted persistence for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-11", "2023-11-25"], "expected": "prediction is approximately 55 * (178/88) ≈ 111, which is greater than 55 (pure persistence), reflecting the seasonal-ratio upward adjustment"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 381.58374551674314. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Sinusoid-analogue blend for long-lag origins.

Mechanism:
1. Read task.json for target_end_date. Read history.csv, sort by date.
2. If n < 1, predict 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 21: pred = last observed admissions (pure persistence).
5. If gap_days > 21:
   a. Compute sinusoid_pred: fit one-harmonic (n>=52) or two-harmonic (n>=100)
      sinusoid via least squares on dayofyear; evaluate at target dayofyear.
      If n < 52, use closest-to-target-365 value as sinusoid_pred.
   b. Compute analogue: find observation closest to (target_end_date - 365 days)
      within ±21 days.
   c. If analogue found: pred = 0.5 * analogue_value + 0.5 * sinusoid_pred.
   d. If no analogue within ±21 days: pred = sinusoid_pred.
6. Clip to max(0, pred). Write prediction.json.

Rationale: The single seasonal analogue is a noisy point estimate; blending it
50/50 with the parametric one-harmonic sinusoid (which smooths over the full
seasonal cycle) reduces forecast variance on the 7 long-lag origins (gap
161-203 days). The sinusoid fitted over all available history provides a
smoothed seasonal shape less sensitive to one week's noise.
"""

import json
import os
import numpy as np
import pandas as pd


def compute_sinusoid_pred(dates, admissions, target_end_date):
    """Fit a parametric sinusoid model and evaluate at target dayofyear."""
    n = len(dates)
    doy = dates.dt.dayofyear.values.astype(float)
    y = admissions.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        # Two-harmonic sinusoid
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
        # One-harmonic sinusoid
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
        # Fallback for n < 52: use closest-to-target-365 value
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
            # Pure persistence: use the single most recent observation
            pred = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: blend sinusoid with seasonal analogue
            sinusoid_pred = compute_sinusoid_pred(
                df["date"], df["admissions"], target_end_date
            )

            # Find seasonal analogue closest to target_end_date - 365 days
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                analogue_value = float(df["admissions"].values[idx])
                pred = 0.5 * analogue_value + 0.5 * sinusoid_pred
            else:
                # No seasonal match within ±21 days; use sinusoid alone
                pred = sinusoid_pred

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
