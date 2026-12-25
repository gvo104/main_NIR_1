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

sample_id: n073. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d001", "hypothesis": "Replacing the uniform mean of observations within plus/minus 14 days of the anchor with a triangular-weighted mean over plus/minus 28 days reduces variance in the seasonal base estimate. The triangular weight (peak=1 at anchor, linearly decreasing to 0 at the window edges) keeps the anchor value most influential while incorporating adjacent weeks, making the base less sensitive to individual noisy observations. This should stabilize the 7 long-lag origins (161-203 day gaps) where the seasonal base is a single dominant component of the forecast.", "implementation_instructions": "Modify only the seasonal_base computation in the long-lag branch (h > 8). Replace the current window (anchor minus 14 days to anchor plus 14 days, uniform mean) with: window from anchor minus 28 days to anchor plus 28 days. For each observation date d in this window, compute weight = 1.0 - abs((d - anchor).days) / 28.0. seasonal_base = sum(weight_i * value_i) / sum(weight_i). If no observations fall in the window, fall back to the nearest single observation (same as parent). If seasonal_base <= 0, fall back to Holt h-step forecast clamped nonnegative (same as parent). All other logic (phase ratio, capping, short-lag branch) remains identical to the parent. Required inputs: history.csv and task.json (same as parent).", "rationale": "In the long_lag fixed input, the anchor is 2023-11-17/18 with value 123 (from calendar_rows). With weekly data, the parent's plus/minus 14-day window captures only 3-4 observations. Widening to plus/minus 28 days with triangular weights incorporates up to 7-8 observations while the anchor still carries the highest weight (1.0 vs 0.5 at 14 days, 0.25 at 21 days). The phase-matched ratio logic remains unchanged.", "title": "Triangular-Weighted Seasonal Window for Long Lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "The anchor is 2023-11-17/18 with value 123. The triangular-weighted seasonal base is a convex combination of observations within plus/minus 28 days of the anchor, so it lies between the min and max of those values. The final prediction equals max(0, seasonal_base * ratio) where ratio is capped at 2.0, so prediction is at most 2.0 times the seasonal base."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 282.6680273702897. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
