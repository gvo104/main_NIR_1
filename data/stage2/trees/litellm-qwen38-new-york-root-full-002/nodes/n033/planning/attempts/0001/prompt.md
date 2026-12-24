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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 286.96091496718896, "summary": "Recent admissions follow a local trend that extrapolates forward. The accelerating upward trend (15→55 in the last two weeks of short_lag) should produce a forecast above the last observed value. Mo | Holt's Double Exponential Smoothing for weekly NY influenza hospital admissions.\n\nMechanism: Fit Holt's level+trend model via grid search on (alpha, beta) minimizing\none-step-ahead MAE on the last 2"}, {"node_id": "n006", "status": "PASS", "mae": 263.66557177020525, "summary": "Blending Holt's trend extrapolation with the annual analogue (same period last year) will reduce MAE on the 28 short-lag origins by incorporating seasonal level information that pure trend extrapola | Holt-Seasonal Blend for weekly NY influenza hospital admissions.\n\nMechanism: For short lags (h <= 8), blend Holt's Double Exponential Smoothing\nextrapolation with the annual analogue (observation cl"}, {"node_id": "n015", "status": "PASS", "mae": 296.22857142857146, "summary": "Adding last year's seasonal change (LY_target - LY_current) to this year's current observation preserves the recent level while incorporating the expected seasonal acceleration. Unlike the ratio met | Additive Seasonal Delta for weekly NY influenza hospital admissions.\n\nMechanism: For short lags (h <= 8), compute the seasonal change observed last year\nbetween the same relative positions (LY_targe"}, {"node_id": "n033", "status": "PASS", "mae": 293.6287875010388, "summary": "For long lags, scaling the annual analogue by the ratio of current season peak to last year's same-period peak (capped at 3x) should reduce MAE when the current flu season is significantly stronger  | Level-Scaled Annual Analogue for weekly NY influenza hospital admissions.\n\nMechanism: For long lags (h > 8), uses the annual analogue (closest observation to\ntarget_end_date - 364 days) scaled by th"}]
```

# Selected parent result

```json
{"mae": 293.6287875010388, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Level-Scaled Annual Analogue for weekly NY influenza hospital admissions.

Mechanism: For long lags (h > 8), uses the annual analogue (closest observation to
target_end_date - 364 days) scaled by the ratio of the current season peak to last
year's same-period peak (capped at 3x). This adjusts for level shifts between seasons,
reducing systematic under-prediction when the current flu season is significantly
stronger than last year.

For short lags (h <= 8), retains the parent's additive seasonal delta logic:
compute the seasonal change observed last year between the same relative positions
(LY_target - LY_current) and add it to the current observation.

Fallbacks:
- Long lag: If no annual analogue found within 365 days, falls back to current_obs.
- Short lag: If either last-year observation is not found within 21 days, falls back
  to Holt's Double Exponential Smoothing with grid search on (alpha, beta).

Applicability: Best when the current flu season has a significantly different level
than last year and the annual analogue exists in the history. The ratio cap at 3.0
prevents over-extrapolation when the level shift is extreme.

Deviation: None from the assigned direction.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def holt_fit(y, alpha, beta):
    """Fit Holt's method, return final level and trend."""
    n = len(y)
    if n < 2:
        return y[0], 0.0

    L = np.zeros(n)
    T = np.zeros(n)
    L[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        L[t] = alpha * y[t] + (1.0 - alpha) * (L[t - 1] + T[t - 1])
        T[t] = beta * (L[t] - L[t - 1]) + (1.0 - beta) * T[t - 1]

    return L[-1], T[-1]


def holt_forecast_h(y, alpha, beta, h):
    """Fit Holt's on full series and forecast h steps ahead."""
    L, T = holt_fit(y, alpha, beta)
    return L + h * T


def holt_one_step_ahead_mae(y, alpha, beta, split_idx):
    """
    Fit on y[:split_idx], then generate one-step-ahead forecasts for y[split_idx:].
    Returns MAE.
    """
    train = y[:split_idx]
    val = y[split_idx:]

    if len(train) < 2 or len(val) == 0:
        return np.inf

    L_curr, T_curr = holt_fit(train, alpha, beta)

    errors = []
    for t in range(len(val)):
        fc = L_curr + T_curr
        errors.append(abs(fc - val[t]))
        L_new = alpha * val[t] + (1.0 - alpha) * (L_curr + T_curr)
        T_curr = beta * (L_new - L_curr) + (1.0 - beta) * T_curr
        L_curr = L_new

    return np.mean(errors)


def find_closest_obs(dates, y, target_date, max_days=21.0):
    """
    Find the observation closest to target_date within max_days.
    Returns (value, days_diff) or (None, None) if not found within max_days.
    """
    date_diffs = np.abs((dates - target_date).total_seconds()) / 86400.0
    idx = int(np.argmin(date_diffs))
    min_diff = date_diffs[idx]
    if min_diff <= max_days:
        return y[idx], min_diff
    return None, None


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    y = history["admissions"].values.astype(float)
    dates = pd.DatetimeIndex(history["date"].values)
    last_obs_date = dates[-1]
    current_obs = y[-1]

    # Compute horizon in weeks
    h = int(round((target_end_date - last_obs_date).days / 7.0))
    h = max(h, 1)

    # Edge case: too few observations
    if len(y) < 4:
        prediction = max(current_obs, 0.0)

    elif h > 8:
        # Long lag: Level-Scaled Annual Analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        val, _ = find_closest_obs(dates, y, analogue_target, max_days=365.0)

        if val is not None:
            # Step 2: current_peak = max admissions in the most recent 26 weeks
            n_weeks = min(26, len(y))
            recent_window = y[-n_weeks:]
            current_peak = float(np.max(recent_window))
            current_peak_local_idx = int(np.argmax(recent_window))
            current_peak_global_idx = len(y) - n_weeks + current_peak_local_idx
            current_peak_date = dates[current_peak_global_idx]

            # Step 3: ly_peak_date = date of current_peak - 364 days
            ly_peak_date = current_peak_date - pd.Timedelta(days=364)

            # Compute ly_peak = max admissions in the 26-week window centered on ly_peak_date
            window_start = ly_peak_date - pd.Timedelta(weeks=13)
            window_end = ly_peak_date + pd.Timedelta(weeks=13)

            mask = (dates >= window_start) & (dates <= window_end)
            if np.any(mask):
                ly_peak = float(np.max(y[mask]))
            else:
                ly_peak = 0.0

            # Step 4: Compute ratio
            if ly_peak < 1.0:
                ratio = 1.0
            else:
                ratio = min(current_peak / ly_peak, 3.0)

            # Step 5: prediction = annual_analogue * ratio
            prediction = val * ratio
        else:
            # Step 6: If no annual analogue found, fall back to current_obs
            prediction = current_obs

        prediction = max(prediction, 0.0)

    else:
        # Short lag: Additive Seasonal Delta (unchanged from parent)
        ly_current_target = last_obs_date - pd.Timedelta(days=364)
        ly_current_val, ly_current_diff = find_closest_obs(
            dates, y, ly_current_target, max_days=21.0
        )

        ly_target_target = target_end_date - pd.Timedelta(days=364)
        ly_target_val, ly_target_diff = find_closest_obs(
            dates, y, ly_target_target, max_days=21.0
        )

        if ly_current_val is not None and ly_target_val is not None:
            seasonal_delta = ly_target_val - ly_current_val
            prediction = current_obs + seasonal_delta
        else:
            # Fallback: Holt's DEX with grid search
            alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
            betas = [0.01, 0.05, 0.1, 0.3, 0.5]

            n = len(y)
            split_idx = int(n * 0.8)
            split_idx = max(split_idx, 2)
            split_idx = min(split_idx, n - 1)

            best_mae = np.inf
            best_alpha, best_beta = 0.3, 0.1

            for alpha in alphas:
                for beta in betas:
                    mae = holt_one_step_ahead_mae(y, alpha, beta, split_idx)
                    if mae < best_mae:
                        best_mae = mae
                        best_alpha, best_beta = alpha, beta

            prediction = holt_forecast_h(y, best_alpha, best_beta, h)

        prediction = max(prediction, 0.0)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = max(current_obs, 0.0)

    # Write output
    Path("./working").mkdir(exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```
