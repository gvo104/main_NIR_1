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

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "Influenza admissions grow approximately exponentially during a season, so the proportional seasonal change (ratio) is a more appropriate signal than the absolute change (additive delta). Replacing the additive seasonal component with a multiplicative ratio should reduce MAE on the 28 short-lag origins where the base level is moderate (50-200), because the ratio correctly scales the expected acceleration with the current level rather than adding a fixed absolute increment.", "implementation_instructions": "For h<=8: (1) Compute ly_current_val and ly_target_val as in the parent (closest obs to last_obs_date-364d and target_end_date-364d within 21 days). (2) If ly_current_val > 5 and ly_target_val is not None: seasonal_ratio = ly_target_val / ly_current_val; seasonal_forecast = current_obs * seasonal_ratio. (3) If ly_current_val <= 5 or either LY value is None: fall back to the parent's additive delta (current_obs + ly_target_val - ly_current_val) if available, else use Holt's alone. (4) Compute Holt's forecast as in the parent (grid search alpha in [0.1,0.3,0.5,0.7,0.9], beta in [0.01,0.05,0.1,0.3,0.5], one-step-ahead MAE on last 20%). (5) prediction = 0.6 * seasonal_forecast + 0.4 * holt_forecast. (6) Clip to max(0, prediction). For h>8: retain parent's annual analogue logic unchanged. Fallback for zero denominators: if ly_current_val == 0, use additive delta if ly_target_val available, else Holt's alone, else current_obs.", "rationale": "In the short_lag case, current_obs=55, ly_current≈88 (2023-11-11), ly_target≈178 (2023-11-25). The additive delta gives 55+(178-88)=145, while the multiplicative ratio gives 55*(178/88)≈111. The ratio better reflects the proportional acceleration expected as a flu season progresses from early to mid-November, and avoids over-predicting when the current level is below last year's level.", "title": "Multiplicative seasonal ratio for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The seasonal component equals 55*(178/88)≈111 (multiplicative), not 55+(178-88)=145 (additive), so the total forecast is lower than the parent's; specifically the 0.6-weighted seasonal contribution is ≈67 vs ≈87 in the parent"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 234.01060739277784. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-Adjusted Seasonal Delta for weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), blend two components:
  1. Additive seasonal delta (weight 0.6): current_obs + (ly_target_val - ly_current_val),
     where ly_current_val is the observation closest to last_obs_date - 364 days and
     ly_target_val is the observation closest to target_end_date - 364 days (both within 21 days).
  2. Holt's Double Exponential Smoothing (weight 0.4): grid search over alpha and beta
     minimizing one-step-ahead MAE on the last 20% of history, then extrapolate h steps.

  prediction = 0.6 * additive_delta_forecast + 0.4 * holt_forecast

Fallbacks:
  - If either ly_current_val or ly_target_val is None: use holt_forecast alone.
  - If n < 4 (insufficient for Holt's): use additive_delta_forecast alone.
  - If both fail: use current_obs.

For long lags (h > 8): retain the parent's annual analogue logic (closest observation
to target_end_date - 364 days within 365 days).

All predictions clipped to max(prediction, 0.0).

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


def compute_holt_forecast(y, h):
    """
    Grid search Holt's parameters and return the h-step forecast.
    Returns None if insufficient data (n < 4).
    """
    n = len(y)
    if n < 4:
        return None

    alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
    betas = [0.01, 0.05, 0.1, 0.3, 0.5]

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

    return holt_forecast_h(y, best_alpha, best_beta, h)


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
        # Long lag: use annual analogue (parent logic unchanged)
        analogue_target = target_end_date - pd.Timedelta(days=364)
        val, _ = find_closest_obs(dates, y, analogue_target, max_days=365.0)
        if val is not None:
            prediction = val
        else:
            prediction = current_obs
        prediction = max(prediction, 0.0)

    else:
        # Short lag: Trend-Adjusted Seasonal Delta (blend)
        # Compute additive seasonal delta
        ly_current_target = last_obs_date - pd.Timedelta(days=364)
        ly_current_val, ly_current_diff = find_closest_obs(
            dates, y, ly_current_target, max_days=21.0
        )

        ly_target_target = target_end_date - pd.Timedelta(days=364)
        ly_target_val, ly_target_diff = find_closest_obs(
            dates, y, ly_target_target, max_days=21.0
        )

        additive_delta_forecast = None
        if ly_current_val is not None and ly_target_val is not None:
            seasonal_delta = ly_target_val - ly_current_val
            additive_delta_forecast = current_obs + seasonal_delta

        # Compute Holt's forecast
        holt_forecast = compute_holt_forecast(y, h)

        # Blend logic
        if additive_delta_forecast is not None and holt_forecast is not None:
            prediction = 0.6 * additive_delta_forecast + 0.4 * holt_forecast
        elif additive_delta_forecast is not None:
            # Holt's failed (n < 4), use additive delta alone
            prediction = additive_delta_forecast
        elif holt_forecast is not None:
            # Seasonal delta failed (missing LY obs), use Holt's alone
            prediction = holt_forecast
        else:
            # Both failed, use current_obs
            prediction = current_obs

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
