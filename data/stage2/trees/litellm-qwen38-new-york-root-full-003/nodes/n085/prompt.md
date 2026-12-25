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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "During flu season growth, week-over-week changes are multiplicative, not additive. Scaling last year's target-date value by the ratio of this year's last observation to last year's same-date value captures the epidemic's relative intensity and trajectory shape, outperforming a linear trend during the ramp-up phase.", "implementation_instructions": "1. Read task.json and history.csv. 2. Compute gap_days. 3. If gap_days <= 21: (a) Find ly_target: closest observation to (target_end_date - 365d) within ±21 days. (b) Find ly_last: closest observation to (last_obs_date - 365d) within ±21 days. (c) If both found and ly_last > 0: ratio = last_obs_admissions / ly_last. If 0.1 <= ratio <= 10: pred = ly_target * ratio. Else: fall through to damped trend. (d) Fallback (damped trend): fit linear trend on last min(4,n) observations, pred = last + 0.6 * slope. If n < 3, pred = last. 4. If gap_days > 21: use unscaled seasonal analogue (closest obs to target-365d within ±21d), with sinusoid_fallback if none found. 5. Clip to max(0, pred).", "rationale": "The short_lag case shows values [7, 0, 5, 7, 15, 55] over 6 weeks — clearly multiplicative growth. The parent's linear trend gives ~64.5, but last year at the same point (2023-11-11) was 88 and at the target (2023-11-25) was 178, a 2x increase. This year's ratio (55/88 = 0.625) applied to last year's target gives 111.25, reflecting that the season is at 62.5% of last year's intensity but following a similar trajectory.", "title": "Seasonal ratio projection for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Prediction equals 178 * (55/88) = 111.25, where 178 is the value at 2023-11-25 (ly_target, closest to 2024-11-23 minus 365d) and 88 is the value at 2023-11-11 (ly_last, closest to 2024-11-09 minus 365d = 2023-11-09, within 2 days)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 331.13292344786015. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio scaling for long-lag origins, with damped trend for short-lag.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 21:
   - Damped linear trend on last min(4, n) observations with damping factor 0.6.
   - Fallback to persistence if n < 3.
4. If gap_days > 21:
   a. Find seasonal_analogue: observation closest to (target_end_date - 365 days)
      within ±21 days. If none within tolerance, use sinusoid fallback.
   b. Compute ratio: take last min(4, n) observations (current season tail).
      For each, find the observation in history closest to (that date - 365 days).
      ratio = mean(current_k) / max(mean(last_year_k), 1.0).
   c. If ratio is finite and 0.1 <= ratio <= 10: prediction = seasonal_analogue * ratio.
      Else: prediction = seasonal_analogue.
5. Clip to max(0, pred).

Deviation: For the last-year matching in step 4b, each matched observation must
be within 28 days of the target date; otherwise the ratio is rejected and the
un-scaled seasonal_analogue is used. This prevents spurious matches when the
history has large seasonal gaps.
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
                pred = float(df["admissions"].iloc[-1])
            else:
                k = min(4, n)
                recent = df["admissions"].values[-k:].astype(float)
                x = np.arange(k, dtype=float)

                x_mean = x.mean()
                y_mean = recent.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (recent - y_mean))

                if Sxx == 0:
                    b = 0.0
                else:
                    b = Sxy / Sxx

                pred = float(recent[-1] + 0.6 * b)
        else:
            # Long-lag: seasonal analogue with ratio scaling
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                seasonal_analogue = float(df["admissions"].values[idx])
            else:
                seasonal_analogue = sinusoid_fallback(
                    df["date"], df["admissions"], target_end_date
                )

            # Compute year-over-year ratio for scaling
            k = min(4, n)
            recent_dates = df["date"].values[-k:]
            recent_vals = df["admissions"].values[-k:].astype(float)

            last_year_vals = []
            ratio_valid = True

            for d in recent_dates:
                target_ly = pd.Timestamp(d) - pd.Timedelta(days=365)
                diffs_ly = np.abs((df["date"] - target_ly).dt.days.values)
                idx_ly = int(np.argmin(diffs_ly))
                if diffs_ly[idx_ly] <= 28:
                    last_year_vals.append(float(df["admissions"].values[idx_ly]))
                else:
                    ratio_valid = False
                    break

            if ratio_valid and len(last_year_vals) == k:
                mean_current = float(np.mean(recent_vals))
                mean_last_year = float(np.mean(last_year_vals))
                ratio = mean_current / max(mean_last_year, 1.0)

                if np.isfinite(ratio) and 0.1 <= ratio <= 10.0:
                    pred = seasonal_analogue * ratio
                else:
                    pred = seasonal_analogue
            else:
                pred = seasonal_analogue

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
