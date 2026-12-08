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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9213.828571428572, "summary": "The value at the same calendar position last year is a strong predictor of the target, because the seasonal cycle repeats with similar amplitude year to year. Expected to be most reliable in the lon | Annual Analogue (52-week offset) forecasting for weekly US influenza hospital admissions.\n\nMechanism: The admissions value at the same calendar position last year\n(target_end_date - 364 days) is use"}, {"node_id": "n005", "status": "PASS", "mae": 6353.980952380951, "summary": "During the flu season ramp-up, weekly admissions follow an accelerating upward trend. Fitting an ordinary least-squares linear trend to the last 4–6 observations and extrapolating to the target date | Short-term linear trend extrapolation for short-lag origins, with annual analogue\nfallback for long-lag origins.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and len(df) >= 4): Fit an "}, {"node_id": "n012", "status": "PASS", "mae": 6278.191694493457, "summary": "Linear extrapolation on 6 points overshoots during deceleration and undershoots during acceleration of flu season. A damped Holt exponential smoothing (phi≈0.85) on the last 10 observations produces | Damped Holt exponential smoothing for short-lag origins, with annual analogue\nfallback for long-lag origins.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and n_rows >= 6): Apply damped"}, {"node_id": "n026", "status": "EXECUTION_ERROR", "mae": null, "summary": "During flu season, the target value is better predicted by last year's value at the same calendar position scaled by the year-over-year level ratio (current/last-year at the last observed date) than | Ratio-scaled annual analogue for short-lag origins, with damped Holt fallback.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and n_rows >= 6):\n  1. Find A = observation closest to (targ"}]
```

# Selected parent result

```json
{"mae": null, "status": "ERROR", "successful_weeks": 7, "total_weeks": 35, "error_category": "execution", "error_messages": ["Execution time: 0.784 seconds.", "Execution time: 0.816 seconds.", "Execution time: 0.796 seconds."]}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Ratio-scaled annual analogue for short-lag origins, with damped Holt fallback.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6):
  1. Find A = observation closest to (target_end_date - 364 days)
  2. Find B = observation closest to (last_date - 364 days)
  3. ratio = last_observed_value / B (capped at 3.0)
  4. prediction = ratio * A
  This captures the seasonal shape from last year while scaling by the
  year-over-year level change at the last observed date.

  Fallbacks:
  - If B < 1: fall back to damped Holt
  - If no observation within 21 days of the analogue date: fall back to damped Holt

- For long-lag origins (target_lag_days > 14): retain parent's logic
  (annual analogue at target - 364, or median if n_rows < 55).

Deviation from plan: None material. The implementation follows the plan exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """Damped Holt exponential smoothing."""
    n = len(y)
    S = np.zeros(n)
    T = np.zeros(n)

    S[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        S[t] = alpha * y[t] + (1 - alpha) * (S[t - 1] + T[t - 1])
        T[t] = beta * (S[t] - S[t - 1]) + (1 - beta) * phi * T[t - 1]

    forecast = S[n - 1]
    for h in range(1, H + 1):
        forecast += (phi**h) * T[n - 1]

    return forecast


def find_closest_observation(df, target_date, max_days=21):
    """
    Find the observation in df closest to target_date.
    Returns (value, distance_in_days) or (None, None) if no obs within max_days.
    """
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_dist = date_diffs.loc[idx]
    if min_dist > max_days:
        return None, None
    return float(df.loc[idx, "admissions"]), int(min_dist)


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
    last_value = float(df["admissions"].iloc[-1])
    target_lag_days = (target_end_date - last_date).days

    if n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = last_value
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: ratio-scaled annual analogue
        # Step 1: Find A (annual analogue for target date)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A, dist_A = find_closest_observation(df, target_analogue_date, max_days=21)

        # Step 2: Find B (annual analogue for last observed date)
        last_analogue_date = last_date - pd.Timedelta(days=364)
        B, dist_B = find_closest_observation(df, last_analogue_date, max_days=21)

        if A is None or B is None or B < 1:
            # Fallback to damped Holt
            n_window = min(10, n_rows)
            y = df["admissions"].tail(n_window).values.astype(float)
            H = max(1, round(target_lag_days / 7))
            prediction = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)
        else:
            ratio = last_value / B
            # Cap ratio at 3.0 to avoid extreme scaling from near-zero denominator
            if ratio > 3.0:
                ratio = 3.0
            prediction = ratio * A
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = last_value
    else:
        # Long-lag: annual analogue at 364-day (52-week) offset
        if n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx = date_diffs.idxmin()
            prediction = float(df.loc[idx, "admissions"])

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = last_value

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
