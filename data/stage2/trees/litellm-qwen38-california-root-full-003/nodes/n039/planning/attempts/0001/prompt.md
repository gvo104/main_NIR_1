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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 839.6479389901948, "summary": "A parametric model with annual and semi-annual sinusoidal components plus linear trend captures the seasonal shape and predicts well at any target date, even when recent data is stale. | Harmonic Regression with Annual Sinusoidal Cycle for weekly California influenza\nhospital admissions forecasting.\n\nModel: y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)\n              + b4*sin"}, {"node_id": "n008", "status": "PASS", "mae": 516.0285714285715, "summary": "The harmonic model's linear trend extrapolation is the primary source of error, especially for the 7 long-lag origins (161-203 days). For the 28 short-lag origins (14 days), the last observation is  | Lag-adaptive forecasting for weekly California influenza hospital admissions.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observed_date).days\n- If target_lag_days <= 28: forecast"}, {"node_id": "n018", "status": "PASS", "mae": 781.0071428571429, "summary": "The single last observation has high week-to-week variance in flu admissions. Averaging the last 4 weeks reduces this variance while still tracking the recent level, expected to reduce MAE on the 28 | Lag-adaptive forecasting for weekly California influenza hospital admissions.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observed_date).days\n- If target_lag_days <= 28: forecast"}, {"node_id": "n039", "status": "PASS", "mae": 864.2195004319723, "summary": "A harmonic regression (annual + semi-annual sinusoids, no linear trend) fitted on all available history captures the November flu-season level more robustly than a single-point seasonal naive, reduc | Harmonic seasonal forecasting for weekly California influenza hospital admissions.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observed_date).days\n- If target_lag_days <= 28: for"}]
```

# Selected parent result

```json
{"mae": 864.2195004319723, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Harmonic seasonal forecasting for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = mean of the last 4 observations (parent's short-lag logic).
- If target_lag_days > 28: fit a parametric harmonic regression (annual + semi-annual sinusoids,
  no linear trend) on all available history using least squares.
  Design matrix: [1, sin(2*pi*t/52), cos(2*pi*t/52), sin(4*pi*t/52), cos(4*pi*t/52)]
  where t = 0, 1, 2, ..., n-1 for sorted observations.
  Forecast at t_target = (target_end_date - dates[0]).days / 7.
  Rationale: a parametric seasonal fit averages over all in-season and off-season
  observations, smoothing out week-to-week noise in the seasonal estimate, which
  is more robust than a single-point seasonal naive on long-lag origins.
- Fallback: if n < 10, lstsq fails, or prediction is non-finite, use the parent's
  seasonal-naive logic (closest observation to target_end_date - 364 days).
- Forecast is clipped to nonnegative.

Applicability: Designed for the observed validation regime where 28 origins
have ~14-day lag and 7 origins have 161-203 day lag. The harmonic model
is expected to reduce MAE on the 7 long-lag origins by being less sensitive
to a single anomalous same-week-last-year observation.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: mean of last 4 observations (or all if fewer)
        k = min(4, n)
        prediction = float(np.mean(y[-k:]))
    else:
        # Long lag: parametric harmonic regression
        prediction = None
        if n >= 10:
            try:
                t = np.arange(n, dtype=float)
                omega1 = 2.0 * np.pi / 52.0
                omega2 = 4.0 * np.pi / 52.0
                X = np.column_stack(
                    [
                        np.ones(n),
                        np.sin(omega1 * t),
                        np.cos(omega1 * t),
                        np.sin(omega2 * t),
                        np.cos(omega2 * t),
                    ]
                )
                coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                b0, b1, b2, b3, b4 = coeffs

                t_target = (target_end_date - dates[0]).days / 7.0
                prediction = (
                    b0
                    + b1 * np.sin(omega1 * t_target)
                    + b2 * np.cos(omega1 * t_target)
                    + b3 * np.sin(omega2 * t_target)
                    + b4 * np.cos(omega2 * t_target)
                )

                if not np.isfinite(prediction):
                    prediction = None
            except np.linalg.LinAlgError:
                prediction = None

        # Fallback: parent's seasonal-naive logic
        if prediction is None:
            target_minus_52w = target_end_date - pd.Timedelta(days=364)
            date_diffs = np.abs((dates - target_minus_52w).days).values
            idx = int(np.argmin(date_diffs))

            if date_diffs[idx] <= 14:
                prediction = float(y[idx])
            else:
                target_month = target_end_date.month
                target_year = target_end_date.year
                mask = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == target_year - 1
                )
                if mask.any():
                    prediction = float(y[mask.values].mean())
                else:
                    prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 516.0285714285715, "node_id": "n008"}, {"mae": 781.0071428571429, "node_id": "n018"}, {"mae": 864.2195004319723, "node_id": "n039"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
