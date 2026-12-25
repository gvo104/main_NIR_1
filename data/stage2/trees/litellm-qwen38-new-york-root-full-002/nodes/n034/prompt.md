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

sample_id: n034. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d000", "hypothesis": "Weekly NY flu admissions retain annual phase, but the short-lag Holt branch uses only recent trend and discards the value 364 days before target. For the 28 14-day origins, blending Holt with a target-364 anchor scaled by a recent 364-day ratio should reduce MAE when the latest weeks are low, noisy, or rapidly changing, while leaving long-lag logic unchanged.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date; target_end_date from task. Let y be admissions and dates be the observed Saturday dates. Compute h=max(1, round((target_end_date-last_obs).days/7)). If len(y)<4, prediction=max(y[-1],0). For h<=8: (1) keep the parent Holt forecast holt_fc using the same alpha/beta grid and h steps, clamped nonnegative. (2) anchor=target_end_date-364 days; seasonal_base=mean of y for dates within +/-7 days of anchor; if none, use the nearest date; if no dates, use median of the last up-to-4 weeks. (3) ratio: for each of the last up-to-6 weeks, find an observation 364 days earlier within +/-3 days; if current>0 and prior>0, add current/prior. If at least 3 ratios are available, ratio=median(ratios) capped to [0.25,4]; otherwise ratio=1. Zero denominators are ignored. (4) seasonal_fc=max(0, seasonal_base*ratio). (5) prediction=0.5*holt_fc+0.5*seasonal_fc. If seasonal_base is missing or <=0, use holt_fc; if holt_fc is unavailable, use max(y[-1],0). Ensure the final value is finite and nonnegative. All ratio pairs use only released history and match the same calendar week as the target horizon.", "rationale": "short_lag recent_rows show 2024-11-09=55 after 7,0,5,7,15, while calendar_rows provide 2023-11-25=178 and 2023-11-11=88; this annual phase signal is currently discarded in the h<=8 branch.", "title": "Seasonal-anchor blend for short-lag Holt", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2024-11-02"], "expected": "h=(2024-11-23-2024-11-09)/7=2, so short-lag branch runs; target-364 anchor 2023-11-25=178 is within +/-7 days, so seasonal_fc uses 178*ratio and the output is a finite nonnegative Holt/seasonal blend."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 308.70805400593713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Year-over-Year Ratio Scaling for Long Lag + Holt's Double Exponential Smoothing for Short Lag.

Mechanism:
- For short lags (h <= 8): Fit Holt's level+trend model via grid search on (alpha, beta)
  minimizing one-step-ahead MAE on the last 20% of history. Forecast h steps ahead.
- For long lags (h > 8):
  1. Compute the annual analogue date (target_end_date - 364 days).
  2. Find all observations within ±14 days of that analogue date; seasonal_base = their mean
     (fallback: single closest observation if <2 found).
  3. Compute year-over-year ratio: for each observation in the last 30 weeks of history,
     check if its date minus 364 days matches an observation in history (within ±3 days).
     If so and the last-year value > 0, record ratio = current / last_year.
     season_ratio = median of valid ratios (or 1.0 if fewer than 4 valid ratios).
  4. prediction = seasonal_base * season_ratio, clamped to nonnegative.

Applicability: The 2023-24 flu season is measurably stronger than 2022-23 in the overlap
period (e.g., 163 vs 37 in late April). Scaling the annual analogue by the median
year-over-year ratio calibrates long-lag forecasts to the current season's intensity,
reducing systematic under- or over-prediction on the 7 long-lag origins (161-203 day gaps).

Deviation: None from the assigned direction. The parent's multi-week seasonal window is
preserved as the base, and the YoY ratio scaling is applied on top.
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
        # Long lag: annual analogue with YoY ratio scaling
        analogue_target = target_end_date - pd.Timedelta(days=364)
        window_start = analogue_target - pd.Timedelta(days=14)
        window_end = analogue_target + pd.Timedelta(days=14)

        # Find all observations within the ±14 day window
        mask = (dates >= window_start) & (dates <= window_end)
        window_values = y[mask]

        if len(window_values) >= 2:
            seasonal_base = float(np.mean(window_values))
        elif len(window_values) == 1:
            seasonal_base = float(window_values[0])
        else:
            # Fallback: find the single closest observation to analogue_target
            date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            seasonal_base = float(y[idx])

        # Fallback: if seasonal_base is 0 or no observations in window, use last observed value
        if seasonal_base <= 0:
            prediction = max(y[-1], 0.0)
        else:
            # Compute year-over-year ratio from last 30 weeks
            n = len(y)
            last_30_start = max(0, n - 30)
            recent_dates = dates[last_30_start:]
            recent_values = y[last_30_start:]

            ratios = []
            for i in range(len(recent_dates)):
                shifted_date = recent_dates[i] - pd.Timedelta(days=364)
                # Find matching observation within ±3 days in full history
                date_diffs = np.abs((dates - shifted_date).total_seconds()) / 86400.0
                min_diff = np.min(date_diffs)
                if min_diff <= 3.0:
                    idx_match = int(np.argmin(date_diffs))
                    last_year_value = y[idx_match]
                    if last_year_value > 0:
                        ratios.append(recent_values[i] / last_year_value)

            if len(ratios) >= 4:
                season_ratio = float(np.median(ratios))
            else:
                season_ratio = 1.0

            prediction = seasonal_base * season_ratio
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
