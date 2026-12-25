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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "Scaling the annual analogue by the ratio of current-season peak to last-year peak at the same calendar window captures relative season severity that the parent's raw analogue discards. On the 7 long-lag origins this should improve forecasts when the current season is notably stronger or weaker than the analogue year.", "implementation_instructions": "1. Keep short-lag logic unchanged (pure Holt grid search over alpha and beta as in parent).\n2. For long lag (h>8):\n   a. Find the annual analogue as in parent: closest observation to (target_end_date - 364 days) within +/-7, then +/-14, then any distance.\n   b. Compute current_season_peak: max of admissions over the last 26 weeks of history (last 26 rows after sorting by date).\n   c. Compute last_year_peak: identify the date range of the last 26 rows [d_min, d_max]. Find all history rows whose dates fall in [d_min - 364 days, d_max - 364 days]. Take max of their admissions. If no rows fall in this window, set last_year_peak = 0.\n   d. Compute ratio: if last_year_peak > 0, ratio = current_season_peak / last_year_peak; else ratio = 1.0 (fallback to parent behavior).\n   e. Forecast = analogue_value * ratio, clipped to >= 0.\n3. Fallback: if len(y)<4, prediction=max(y[-1],0). If no valid analogue found, use current_season_peak * 0.1 as a rough estimate.\n4. Ensure output is finite and nonnegative.", "rationale": "In the long_lag case the 2023-2024 season peaked at 411 (2024-04-06), while the 2022-2023 season (history starts 2022-10-01 with values 28,38,48 in early October) was clearly less intense. The raw analogue of 123 (2023-11-18) does not account for this intensity difference. The calendar_rows also show 2023-04-29 had only 37 admissions, confirming the prior season was much weaker. Scaling by the peak ratio should produce a higher, more accurate forecast.", "title": "Season-intensity-scaled annual analogue for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-06", "2023-11-18", "2024-04-27"], "expected": "The current season peak (411 on 2024-04-06) exceeds the 2022-2023 season's peak in the same calendar window (the prior season shows 2023-04-29 at only 37), so the intensity ratio is > 1 and the scaled forecast should be greater than 123 (the raw analogue at 2023-11-18)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 286.96091496718896. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Pure Holt (short lag) + closest annual analogue (long lag).

Mechanism:
- For short lags (h <= 8): Fit Holt's linear trend method via grid search over
  alpha in [0.1, 0.3, 0.5, 0.7, 0.9] and beta in [0.01, 0.05, 0.1, 0.3, 0.5],
  minimizing one-step-ahead MAE on the last 20% of history. Forecast = L + h*T.
- For long lags (h > 8): Find the single observation closest to
  (target_end_date - 364 days) within ±7 days, then ±14 days, then any distance.
  Use that value as the forecast.

Applicability: Pure Holt outperforms seasonal-ratio blends on short-lag origins
where the trend is the dominant signal. For long lags, a single-point annual
analogue avoids mixing different seasonal phases that a window mean would introduce.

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


def find_closest_obs_value(dates, y, target_date, max_days):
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
        # Long lag: single-point annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Try ±7 days first
        val = find_closest_obs_value(dates, y, analogue_target, max_days=7)
        if val is None:
            # Try ±14 days
            val = find_closest_obs_value(dates, y, analogue_target, max_days=14)
        if val is None:
            # Fallback: single closest observation regardless of distance
            date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            val = float(y[idx])

        prediction = max(val, 0.0)

    else:
        # Short lag: pure Holt via grid search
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
