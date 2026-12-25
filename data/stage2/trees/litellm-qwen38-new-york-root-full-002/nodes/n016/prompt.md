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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "The 2023-24 flu season is measurably stronger than 2022-23 in the overlap period (e.g., 163 vs 37 in late April). Scaling the annual analogue by the median year-over-year ratio will calibrate long-lag forecasts to the current season's intensity, reducing systematic under- or over-prediction on the 7 long-lag origins (161-203 day gaps).", "implementation_instructions": "1. Read history.csv and task.json. Compute h = (target_end_date - last_obs_date).days / 7.\n2. If h > 8 (long lag):\n   a. Compute analogue_date = target_end_date - 364 days.\n   b. Find all observations within ±14 days of analogue_date. Let seasonal_base = their mean (fallback: single closest observation if <2 found).\n   c. Compute year-over-year ratio:\n      - For each observation in the last 30 weeks of history, compute its date minus 364 days.\n      - If that shifted date matches an observation in history (within ±3 days), and the last-year value > 0, record ratio_i = current_value / last_year_value.\n      - season_ratio = median of all valid ratio_i values.\n      - If fewer than 4 valid ratios, set season_ratio = 1.0.\n   d. prediction = seasonal_base * season_ratio.\n   e. Clamp to max(prediction, 0.0).\n3. If h <= 8 (short lag): use parent's Holt's grid-search approach unchanged.\n4. Fallback: if seasonal_base is 0 or no observations in window, use last observed value.\n5. Write prediction to ./working/prediction.json.", "rationale": "In the long_lag fixed input, the last observation 2024-04-27 has 163 admissions while the same calendar position last year (2023-04-29) had only 37. The raw annual analogue for 2024-11-16 is 123 (from 2023-11-18), but the current season is running ~4x higher in spring, suggesting the November target will also exceed last year's level.", "title": "Year-over-year ratio scaling for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29", "2024-04-27"], "expected": "Prediction is finite and positive. Since 2024-04-27 (163) far exceeds 2023-04-29 (37), the computed year-over-year ratio exceeds 1, so the prediction should be greater than the raw annual analogue value of 123 from 2023-11-18."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 289.1437721100461. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-Week Seasonal Window for Long Lag + Holt's Double Exponential Smoothing for Short Lag.

Mechanism:
- For short lags (h <= 8): Fit Holt's level+trend model via grid search on (alpha, beta)
  minimizing one-step-ahead MAE on the last 20% of history. Forecast h steps ahead.
- For long lags (h > 8): Compute the annual analogue date (target_end_date - 364 days),
  then find all observations in history whose date falls within a ±14-day window around
  that analogue date. If 2 or more observations exist, prediction is their mean.
  If exactly 1 exists, use that value. If 0 exist (shouldn't happen), use the single
  closest observation to the analogue date.

Applicability: The multi-week seasonal window reduces forecast variance on long-lag
origins (161-203 day gaps) where a single-point analogue is fragile. Averaging 2-4
weeks centered on the annual analogue date provides a more stable seasonal level
estimate, reducing the impact of any single-week reporting noise or atypical variation.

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

    # Fit on training
    L_curr, T_curr = holt_fit(train, alpha, beta)

    # One-step-ahead forecasts over validation
    errors = []
    for t in range(len(val)):
        fc = L_curr + T_curr
        errors.append(abs(fc - val[t]))
        # Update with actual value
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
        # Long lag: use multi-week seasonal window around annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        window_start = analogue_target - pd.Timedelta(days=14)
        window_end = analogue_target + pd.Timedelta(days=14)

        # Find all observations within the ±14 day window
        mask = (dates >= window_start) & (dates <= window_end)
        window_values = y[mask]

        if len(window_values) >= 2:
            prediction = float(np.mean(window_values))
        elif len(window_values) == 1:
            prediction = float(window_values[0])
        else:
            # Fallback: find the single closest observation to analogue_target
            date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            prediction = float(y[idx])

        prediction = max(prediction, 0.0)

    else:
        # Short lag: grid search Holt's parameters
        alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
        betas = [0.01, 0.05, 0.1, 0.3, 0.5]

        n = len(y)
        split_idx = int(n * 0.8)
        # Ensure at least 2 points in each split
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

        # Refit on full data and forecast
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
