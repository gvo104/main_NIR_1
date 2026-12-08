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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9213.828571428572, "summary": "The value at the same calendar position last year is a strong predictor of the target, because the seasonal cycle repeats with similar amplitude year to year. Expected to be most reliable in the lon | Annual Analogue (52-week offset) forecasting for weekly US influenza hospital admissions.\n\nMechanism: The admissions value at the same calendar position last year\n(target_end_date - 364 days) is use"}, {"node_id": "n005", "status": "PASS", "mae": 6353.980952380951, "summary": "During the flu season ramp-up, weekly admissions follow an accelerating upward trend. Fitting an ordinary least-squares linear trend to the last 4–6 observations and extrapolating to the target date | Short-term linear trend extrapolation for short-lag origins, with annual analogue\nfallback for long-lag origins.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and len(df) >= 4): Fit an "}, {"node_id": "n012", "status": "PASS", "mae": 6278.191694493457, "summary": "Linear extrapolation on 6 points overshoots during deceleration and undershoots during acceleration of flu season. A damped Holt exponential smoothing (phi≈0.85) on the last 10 observations produces | Damped Holt exponential smoothing for short-lag origins, with annual analogue\nfallback for long-lag origins.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and n_rows >= 6): Apply damped"}, {"node_id": "n027", "status": "PASS", "mae": 7050.134551636314, "summary": "For long-lag origins (161-203 days ahead, targeting the next flu season), the plain annual analogue captures the seasonal position but not the year-over-year intensity shift. Scaling the annual anal | Seasonal-ratio adjusted annual analogue for long-lag origins, with damped Holt\nexponential smoothing for short-lag origins.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and n_rows >= 6"}]
```

# Selected parent result

```json
{"mae": 7050.134551636314, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Seasonal-ratio adjusted annual analogue for long-lag origins, with damped Holt
exponential smoothing for short-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6): Apply damped
  Holt's method to the last min(10, n_rows) observations with alpha=0.5,
  beta=0.3, phi=0.85. The forecast horizon H = max(1, round(target_lag_days/7)).
- For long-lag origins (target_lag_days > 14 and n_rows >= 55):
  1. Find annual analogue A: the observation closest to target_end_date - 364 days.
  2. Take the last 4 observations. For each, find the closest observation in
     history to (that date - 364 days). Require within 21 days.
  3. Compute ratio = current_avg / LY_avg, clipped to [0.3, 3.0].
  4. prediction = ratio * A, clipped to [0, infinity).
  Fallbacks: if LY_avg < 50 or fewer than 4 of the last 4 observations have a
  matching last-year observation within 21 days, use plain annual analogue A.
- For long-lag with n_rows < 55: use median of all admissions.
- Fallbacks: if n_rows < 4, use last observed value.

Deviation from plan: None material. The implementation follows the plan exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """
    Damped Holt exponential smoothing.

    Parameters:
        y: array of observed values (length n >= 2)
        alpha: level smoothing parameter
        beta: trend smoothing parameter
        phi: damping parameter
        H: forecast horizon in steps

    Returns:
        Point forecast for H steps ahead.
    """
    n = len(y)
    S = np.zeros(n)
    T = np.zeros(n)

    S[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        S[t] = alpha * y[t] + (1 - alpha) * (S[t - 1] + T[t - 1])
        T[t] = beta * (S[t] - S[t - 1]) + (1 - beta) * phi * T[t - 1]

    # Forecast: S[n-1] + sum_{h=1}^{H} phi^h * T[n-1]
    forecast = S[n - 1]
    for h in range(1, H + 1):
        forecast += (phi**h) * T[n - 1]

    return forecast


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_date).days

    if n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = float(df["admissions"].iloc[-1])
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: damped Holt exponential smoothing
        n_window = min(10, n_rows)
        y = df["admissions"].tail(n_window).values.astype(float)
        H = max(1, round(target_lag_days / 7))
        prediction = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)
        prediction = max(0.0, float(prediction))
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch
        if n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            # Step 1: Annual analogue A
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx = date_diffs.idxmin()
            A = float(df.loc[idx, "admissions"])

            # Step 2: Last 4 observations and their last-year counterparts
            last4 = df.tail(4)
            current_vals = last4["admissions"].values.astype(float)
            current_avg = float(np.mean(current_vals))

            ly_vals = []
            matches = 0
            for _, row in last4.iterrows():
                ly_date = row["date"] - pd.Timedelta(days=364)
                diffs = (df["date"] - ly_date).abs()
                min_diff = diffs.min()
                if min_diff <= pd.Timedelta(days=21):
                    ly_idx = diffs.idxmin()
                    ly_vals.append(float(df.loc[ly_idx, "admissions"]))
                    matches += 1

            # Fallback: if fewer than 4 of last 4 have matching last-year obs
            if matches < 4:
                prediction = A
            else:
                LY_avg = float(np.mean(ly_vals))
                if LY_avg < 50:
                    # Fallback: denominator too small, use plain analogue
                    prediction = A
                else:
                    ratio = current_avg / LY_avg
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    prediction = ratio * A
                    prediction = max(0.0, float(prediction))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df["admissions"].iloc[-1])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
