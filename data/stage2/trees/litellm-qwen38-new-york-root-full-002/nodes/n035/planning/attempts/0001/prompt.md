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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 286.96091496718896, "summary": "Recent admissions follow a local trend that extrapolates forward. The accelerating upward trend (15→55 in the last two weeks of short_lag) should produce a forecast above the last observed value. Mo | Holt's Double Exponential Smoothing for weekly NY influenza hospital admissions.\n\nMechanism: Fit Holt's level+trend model via grid search on (alpha, beta) minimizing\none-step-ahead MAE on the last 2"}, {"node_id": "n007", "status": "PASS", "mae": 289.1437721100461, "summary": "Averaging 2-4 weeks centered on the annual analogue date (target_end_date - 364 days) will reduce forecast variance on the 7 long-lag origins (161-203 day gaps) compared to a single-point analogue.  | Multi-Week Seasonal Window for Long Lag + Holt's Double Exponential Smoothing for Short Lag.\n\nMechanism:\n- For short lags (h <= 8): Fit Holt's level+trend model via grid search on (alpha, beta)\n  mi"}, {"node_id": "n016", "status": "PASS", "mae": 308.70805400593713, "summary": "The 2023-24 flu season is measurably stronger than 2022-23 in the overlap period (e.g., 163 vs 37 in late April). Scaling the annual analogue by the median year-over-year ratio will calibrate long-l | Year-over-Year Ratio Scaling for Long Lag + Holt's Double Exponential Smoothing for Short Lag.\n\nMechanism:\n- For short lags (h <= 8): Fit Holt's level+trend model via grid search on (alpha, beta)\n  "}, {"node_id": "n035", "status": "PASS", "mae": 282.6680273702897, "summary": "Parent's long-lag ratio uses the last 30 weeks, mixing spring and fall phases. For 161-203 day gaps, a late-April ratio can inflate a November forecast. Restricting ratio evidence to +/-4 weeks arou | Phase-matched YoY ratio for long lag + Holt's Double Exponential Smoothing for short lag.\n\nMechanism:\n- For short lags (h <= 8): Fit Holt's level+trend model via grid search on (alpha, beta)\n  minim"}]
```

# Selected parent result

```json
{"mae": 282.6680273702897, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Phase-matched YoY ratio for long lag + Holt's Double Exponential Smoothing for short lag.

Mechanism:
- For short lags (h <= 8): Fit Holt's level+trend model via grid search on (alpha, beta)
  minimizing one-step-ahead MAE on the last 20% of history. Forecast h steps ahead.
- For long lags (h > 8):
  1. anchor = target_end_date - 364 days (the annual analogue).
  2. seasonal_base = mean of observations within ±14 days of anchor.
     Fallback: nearest single observation; if none or <= 0, use Holt forecast h steps
     clamped nonnegative, or max(y[-1], 0) if unavailable.
  3. Phase ratio: restrict evidence to observations within ±28 days of anchor.
     For each such observation d with value x > 0, find d - 364 days within ±3 days
     in history with value z > 0. If found, record ratio x/z.
  4. If >= 3 valid ratios: raw = median(ratios), confidence = min(1, count/4),
     ratio = 1 + (raw - 1) * confidence, capped to [0.5, 2.0].
     Otherwise ratio = 1.
  5. prediction = max(0, seasonal_base * ratio).

Applicability: The parent used the last 30 weeks of history for the YoY ratio, which
mixes spring and fall phases. For 161-203 day gaps, a late-April ratio (e.g., 163/37 ≈ 4.4)
can inflate a November forecast. By restricting ratio evidence to ±28 days around the
anchor (the same calendar phase as the target), we avoid cross-phase contamination.
If phase evidence is weak (< 3 valid ratios), the forecast reverts to the unscaled
seasonal analogue, which is a safe default.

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

    # Compute horizon in weeks
    h = int(round((target_end_date - last_obs_date).days / 7.0))
    h = max(h, 1)

    # Edge case: too few observations
    if len(y) < 4:
        prediction = max(y[-1], 0.0)

    elif h > 8:
        # Long lag: phase-matched annual analogue with YoY ratio
        anchor = target_end_date - pd.Timedelta(days=364)

        # Step 1: seasonal_base from ±14 days of anchor
        window_start = anchor - pd.Timedelta(days=14)
        window_end = anchor + pd.Timedelta(days=14)
        mask = (dates >= window_start) & (dates <= window_end)
        window_values = y[mask]

        if len(window_values) >= 2:
            seasonal_base = float(np.mean(window_values))
        elif len(window_values) == 1:
            seasonal_base = float(window_values[0])
        else:
            # Fallback: nearest observation to anchor
            date_diffs = np.abs((dates - anchor).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            seasonal_base = float(y[idx])

        # If seasonal_base <= 0, try Holt or last value
        if seasonal_base <= 0:
            alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
            betas = [0.01, 0.05, 0.1, 0.3, 0.5]
            n = len(y)
            split_idx = max(2, min(int(n * 0.8), n - 1))
            best_mae = np.inf
            best_alpha, best_beta = 0.3, 0.1
            for alpha in alphas:
                for beta in betas:
                    mae = holt_one_step_ahead_mae(y, alpha, beta, split_idx)
                    if mae < best_mae:
                        best_mae = mae
                        best_alpha, best_beta = alpha, beta
            holt_pred = holt_forecast_h(y, best_alpha, best_beta, h)
            if np.isfinite(holt_pred) and holt_pred > 0:
                prediction = holt_pred
            else:
                prediction = max(y[-1], 0.0)
        else:
            # Step 2: Phase ratio from ±28 days of anchor
            phase_start = anchor - pd.Timedelta(days=28)
            phase_end = anchor + pd.Timedelta(days=28)
            phase_mask = (dates >= phase_start) & (dates <= phase_end)
            phase_indices = np.where(phase_mask)[0]

            ratios = []
            for i in phase_indices:
                x = y[i]
                if x <= 0:
                    continue
                # Find d - 364 within ±3 days in full history
                shifted_date = dates[i] - pd.Timedelta(days=364)
                date_diffs = np.abs((dates - shifted_date).total_seconds()) / 86400.0
                min_diff = np.min(date_diffs)
                if min_diff <= 3.0:
                    idx_match = int(np.argmin(date_diffs))
                    z = y[idx_match]
                    if z > 0:
                        ratios.append(x / z)

            if len(ratios) >= 3:
                raw = float(np.median(ratios))
                confidence = min(1.0, len(ratios) / 4.0)
                ratio = 1.0 + (raw - 1.0) * confidence
                ratio = max(0.5, min(2.0, ratio))
            else:
                ratio = 1.0

            prediction = seasonal_base * ratio
            prediction = max(prediction, 0.0)

    else:
        # Short lag: grid search Holt's parameters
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
        prediction = max(y[-1], 0.0)

    # Write output
    Path("./working").mkdir(exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```
