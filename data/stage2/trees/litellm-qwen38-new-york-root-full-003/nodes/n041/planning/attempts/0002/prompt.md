# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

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

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 647.3364758725718, "summary": "A parametric seasonal curve (two Fourier harmonics) captures the annual shape and predicts any target date regardless of data gap; robust across both lag regimes. | Two-Harmonic Seasonal Sinusoid for weekly NY influenza hospital admissions.\n\nMechanism: Fit a parametric seasonal curve using Fourier harmonics via least squares.\n- >= 100 rows: two harmonics (5 par"}, {"node_id": "n008", "status": "PASS", "mae": 506.23885714285717, "summary": "For origins where the last observation is within 21 days of the target (28 of 35 origins), the current level is the dominant predictor. The sinusoid ignores recent values entirely, producing forecas | Recency-weighted level for short lag, with seasonal analogue fallback for long lag.\n\nMechanism:\n1. Compute gap_days = (target_end_date - last_obs_date).days\n2. If gap_days <= 21: take the last min(4"}, {"node_id": "n019", "status": "PASS", "mae": 284.99428571428575, "summary": "A damped linear trend over the last 4 observations, extrapolated one step forward, will capture short-term epidemic momentum (rising or falling) that neither persistence nor weighted average can rep | Damped linear trend extrapolation for short lag, with seasonal analogue fallback for long lag.\n\nMechanism:\n1. Compute gap_days = (target_end_date - last_obs_date).days\n2. If gap_days <= 21 and n >= "}, {"node_id": "n041", "status": "PASS", "mae": 331.13292344786015, "summary": "For the 7 long-lag origins (gaps 161-203 days), the parent uses only the closest observation to target-365d, discarding information about the current season's relative intensity. Scaling the seasona | Seasonal ratio scaling for long-lag origins, with damped trend for short-lag.\n\nMechanism:\n1. Read task.json and history.csv.\n2. Compute gap_days = (target_end_date - last_obs_date).days.\n3. If gap_d"}]
```

# Selected parent result

```json
{"mae": 331.13292344786015, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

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
