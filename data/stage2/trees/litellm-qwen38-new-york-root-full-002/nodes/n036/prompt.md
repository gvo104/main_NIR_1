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

sample_id: n036. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d000", "hypothesis": "The parent's seasonal-ratio blend is harmful: parent MAE 296.61 vs n002 (pure Holt) at 286.96. Reverting to pure Holt for short lag recovers the ~10-point loss. For long lag, a single-point annual analogue is preferred over a window mean because the season changes rapidly and averaging over ±14 days mixes different seasonal phases, as evidenced by n007's multi-week window (289.14) being worse than n002's pure Holt (286.96).", "implementation_instructions": "1. Read ./input/history.csv (date, admissions) and ./input/task.json (target_end_date). 2. Sort by date. Compute h = max(1, round((target_end_date - last_obs_date).days / 7.0)). 3. If len(y) < 4: prediction = max(y[-1], 0). 4. If h <= 8 (short lag): Fit Holt's via grid search over alpha in [0.1,0.3,0.5,0.7,0.9] and beta in [0.01,0.05,0.1,0.3,0.5], minimizing one-step-ahead MAE on the last 20% of history (split at index max(2, min(n-1, int(n*0.8)))). prediction = max(L + h*T, 0). 5. If h > 8 (long lag): analogue_date = target_end_date - 364 days. Find the observation with date closest to analogue_date within ±7 days. If found, prediction = that value. If not found within ±7, search ±14 days. If still not found, use the single closest observation regardless of distance. prediction = max(value, 0). 6. Fallback for non-finite: prediction = max(y[-1], 0). 7. Write {\"prediction\": float(prediction)} to ./working/prediction.json.", "rationale": "n002 (pure Holt, MAE 286.96) outperforms both n007 (Holt + multi-week window, 289.14) and the parent (seasonal-ratio blend + multi-week window, 296.61). The 28 short-lag origins dominate the score (80%), and pure Holt is the proven best for them. For the 7 long-lag origins, the window mean likely introduces bias by averaging over a changing season.", "title": "Pure Holt (short) + closest annual analogue (long)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Method takes short-lag branch (h=2). With recent values 15→55 showing strong upward trend, Holt extrapolation with h=2 must yield prediction > 55 (the last observed value on 2024-11-09)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 296.6140842429583. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal-ratio blend for short lag + Multi-week seasonal window for long lag.

Mechanism:
- For short lags (h <= 8): Blend Holt's trend extrapolation with a seasonally-ratio-adjusted anchor.
  a. Fit Holt's via grid search on (alpha, beta) minimizing one-step-ahead MAE on last 20% of history.
     Get holt_pred = L + h*T.
  b. Compute seasonal-ratio forecast:
     - For the last 8 weeks of history, for each week find the observation at (date - 364 days)
       within ±3 days. If found and value > 0, compute ratio_i = current_i / last_year_i.
     - season_ratio = median of valid ratios (fallback: 1.0 if fewer than 3 valid).
     - Find the observation closest to (target_end_date - 364 days) within ±7 days.
       Let seasonal_base = its value (fallback: last observed value if none found).
     - seasonal_pred = season_ratio * seasonal_base.
  c. prediction = 0.5 * holt_pred + 0.5 * seasonal_pred.
  d. Clamp to max(prediction, 0.0).
- For long lags (h > 8): Use multi-week seasonal window (±14 days around annual analogue).

Applicability: The blend reduces over-prediction when the recent trend is steep but the seasonal
peak is near. The seasonal ratio (scaled by current-to-last-year level) provides a calibrating
anchor that pulls the forecast toward the expected seasonal level.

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


def find_closest_obs(dates, y, target_date, max_days=3):
    """Find the observation closest to target_date within max_days. Return value or None."""
    date_diffs = np.abs((dates - target_date).total_seconds()) / 86400.0
    min_diff = np.min(date_diffs)
    if min_diff <= max_days:
        idx = int(np.argmin(date_diffs))
        return float(y[idx])
    return None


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
        # Long lag: multi-week seasonal window around annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        window_start = analogue_target - pd.Timedelta(days=14)
        window_end = analogue_target + pd.Timedelta(days=14)

        mask = (dates >= window_start) & (dates <= window_end)
        window_values = y[mask]

        if len(window_values) >= 2:
            prediction = float(np.mean(window_values))
        elif len(window_values) == 1:
            prediction = float(window_values[0])
        else:
            date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            prediction = float(y[idx])

        prediction = max(prediction, 0.0)

    else:
        # Short lag: blend Holt's with seasonal-ratio anchor

        # Step a: Fit Holt's via grid search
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

        holt_pred = holt_forecast_h(y, best_alpha, best_beta, h)

        # Step b: Seasonal-ratio forecast
        # Last 8 weeks of history
        last_8 = min(8, len(y))
        recent_dates = dates[-last_8:]
        recent_values = y[-last_8:]

        ratios = []
        for i in range(last_8):
            target_prev = recent_dates[i] - pd.Timedelta(days=364)
            val = find_closest_obs(dates, y, target_prev, max_days=3)
            if val is not None and val > 0:
                ratios.append(recent_values[i] / val)

        if len(ratios) >= 3:
            season_ratio = float(np.median(ratios))
        else:
            season_ratio = 1.0

        # Find seasonal base: observation closest to (target_end_date - 364 days)
        seasonal_analogue = target_end_date - pd.Timedelta(days=364)
        seasonal_base = find_closest_obs(dates, y, seasonal_analogue, max_days=7)

        # Fallback for seasonal_base: try wider window
        if seasonal_base is None:
            seasonal_base = find_closest_obs(dates, y, seasonal_analogue, max_days=14)

        # Final fallback: last observed value
        if seasonal_base is None:
            seasonal_base = float(y[-1])

        seasonal_pred = season_ratio * seasonal_base

        # Step 4: Fallback if seasonal_base is 0 or no seasonal analogue found
        if seasonal_base == 0:
            prediction = max(holt_pred, 0.0)
        else:
            # Step c: Blend
            prediction = 0.5 * holt_pred + 0.5 * seasonal_pred
            # Step d: Clamp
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
