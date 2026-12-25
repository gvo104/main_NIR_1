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

sample_id: n077. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d001", "hypothesis": "Replacing the peak ratio (max/max) with a ratio of trimmed means (mean of top 25% values in each 26-week window) reduces sensitivity to single-week reporting anomalies or localized spikes. A single extreme week can distort the peak ratio by 20-50%, while a trimmed mean over 6-7 weeks is more stable. Expected effect: more reliable inter-annual scaling on the 7 long-lag origins, reducing occasional large errors from outlier-driven ratio distortion.", "implementation_instructions": "In the long-lag branch (h > 8), replace the peak computation. For this_year: take all values in the 26-week window ending at last_obs_date, sort descending, take the mean of the top max(4, ceil(0.25*n)) values. Do the same for last_year (26-week window ending at last_obs_date - 364 days). Compute ratio = this_year_trimmed / last_year_trimmed. If last_year_trimmed <= 0 or either window is empty, set ratio = 1.0 (use unscaled annual analogue). prediction = ratio * annual_analogue, clamped to >= 0. All other logic (analogue search, short-lag branch, output) remains identical. Required inputs: history.csv, task.json. Fallback: if either window has fewer than 4 observations, use the mean of all available values in that window instead of the trimmed mean; if a window is empty, set ratio = 1.0.", "rationale": "The parent's long-lag ratio uses the single maximum value in a 26-week window. For the long_lag case, the 26-week window ending 2024-04-27 includes values like 411 (2024-04-06) and 392 (2024-03-30). If one of these were a reporting artifact, the ratio would be distorted. A trimmed mean over the top 25% (6-7 values) is more robust while still capturing seasonal intensity.", "title": "Trimmed-mean seasonal ratio for long-lag scaling", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-06", "2024-04-27"], "expected": "Program enters the long-lag branch (h=29), computes trimmed-mean ratio from the 26-week windows, multiplies by the annual analogue (~123 from 2023-11-18), and writes a finite nonnegative prediction."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 284.3611310396563. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Pure Holt (short lag) + Peak-ratio scaled annual analogue (long lag).

Mechanism:
- For short lags (h <= 8): Pure Holt's method with grid search over (alpha, beta)
  minimizing one-step-ahead MAE on the last 20% of history.
  prediction = max(L + h*T, 0).
- For long lags (h > 8): Scale the annual analogue by the ratio of this year's
  spring peak to last year's spring peak.
  a. Find the annual analogue: value closest to (target_end_date - 364 days),
     searching ±7 days first, then ±14, then closest overall.
  b. this_year_peak = max admissions in the 26 weeks ending at last_obs_date.
  c. last_year_ref_date = last_obs_date - 364 days.
     last_year_peak = max admissions in the 26 weeks ending at last_year_ref_date.
  d. If both peaks exist and last_year_peak > 0:
       prediction = (this_year_peak / last_year_peak) * annual_analogue
     Else: prediction = annual_analogue.
  e. Clamp: prediction = max(prediction, 0).

Rationale: A stronger spring season typically precedes a stronger fall season.
Scaling the annual analogue by the inter-annual peak ratio captures season
intensity variation that the parent's unscaled multi-week window ignores.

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


def find_closest_obs(dates, y, target_date, max_days=None):
    """
    Find the observation closest to target_date.
    If max_days is given, only return if within that tolerance.
    Returns (value, distance_days) or (None, inf).
    """
    date_diffs = np.abs((dates - target_date).total_seconds()) / 86400.0
    min_diff = np.min(date_diffs)
    if max_days is not None and min_diff > max_days:
        return None, np.inf
    idx = int(np.argmin(date_diffs))
    return float(y[idx]), float(min_diff)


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
        prediction = max(float(y[-1]), 0.0)

    elif h > 8:
        # Long lag: peak-ratio scaled annual analogue

        # (a) Find annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Try ±7 days first
        annual_analogue, _ = find_closest_obs(dates, y, analogue_date, max_days=7)
        if annual_analogue is None:
            # Fallback: ±14 days
            annual_analogue, _ = find_closest_obs(dates, y, analogue_date, max_days=14)
        if annual_analogue is None:
            # Fallback: closest overall
            annual_analogue, _ = find_closest_obs(
                dates, y, analogue_date, max_days=None
            )

        # (b) this_year_peak = max admissions in 26 weeks ending at last_obs_date
        this_year_window_start = last_obs_date - pd.Timedelta(days=182)
        this_year_mask = (dates >= this_year_window_start) & (dates <= last_obs_date)
        this_year_values = y[this_year_mask]

        if len(this_year_values) > 0:
            this_year_peak = float(np.max(this_year_values))
        else:
            this_year_peak = None

        # (c) last_year_ref_date = last_obs_date - 364 days
        last_year_ref_date = last_obs_date - pd.Timedelta(days=364)
        last_year_window_start = last_year_ref_date - pd.Timedelta(days=182)
        last_year_mask = (dates >= last_year_window_start) & (
            dates <= last_year_ref_date
        )
        last_year_values = y[last_year_mask]

        if len(last_year_values) > 0:
            last_year_peak = float(np.max(last_year_values))
        else:
            last_year_peak = None

        # (d) Compute prediction
        if (
            this_year_peak is not None
            and last_year_peak is not None
            and last_year_peak > 0
        ):
            peak_ratio = this_year_peak / last_year_peak
            prediction = peak_ratio * annual_analogue
        else:
            prediction = annual_analogue

        # (e) Clamp
        prediction = max(float(prediction), 0.0)

    else:
        # Short lag: Pure Holt grid search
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
        prediction = max(float(prediction), 0.0)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = max(float(y[-1]), 0.0)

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
