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

sample_id: n074. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d000", "hypothesis": "Damping the Holt trend (phi<1) prevents over-extrapolation when the recent trend is steep but the seasonal cycle is near a turning point. On the 28 short-lag origins this should reduce MAE when the last 2-3 weeks show a sharp trend likely to moderate. The damped forecast L+T*(phi+phi^2) is strictly below L+2T for any phi<1, capping the upward extrapolation.", "implementation_instructions": "1. Modify holt_fit to accept phi: L[t]=alpha*y[t]+(1-alpha)*(L[t-1]+phi*T[t-1]); T[t]=beta*(L[t]-L[t-1])+(1-beta)*phi*T[t-1]. Initial: L[0]=y[0], T[0]=y[1]-y[0].\n2. Forecast h steps: L[n]+T[n]*sum(phi^i, i=1..h). For phi!=1 use closed form T[n]*phi*(1-phi^h)/(1-phi); for phi==1 use T[n]*h.\n3. One-step-ahead validation: fit on y[:split_idx], then iterate over y[split_idx:]: fc=L+phi*T; record |fc-y[t]|; update L_new=alpha*y[t]+(1-alpha)*(L+phi*T); T_new=beta*(L_new-L)+(1-beta)*phi*T; L=L_new; T=T_new.\n4. Grid search: alpha in [0.1,0.3,0.5,0.7,0.9], beta in [0.01,0.05,0.1,0.3,0.5], phi in [0.5,0.7,0.8,0.9,1.0]. Minimize validation MAE.\n5. Keep long-lag logic unchanged (single-point annual analogue with fallback chain).\n6. Fallback: if len(y)<4, prediction=max(y[-1],0). If grid search finds no finite MAE, default alpha=0.3,beta=0.1,phi=1.0 (parent behavior).", "rationale": "In the short_lag case the last two weeks show 15 then 55 (+40/week). Pure Holt with high beta extrapolates this linearly to ~135+ for 2 weeks ahead. The seasonal pattern (last year 88 then 178, a gentler +90 over 2 weeks) suggests the true trajectory is less steep. A damped trend with phi~0.5-0.8 produces a more moderate forecast, and since phi=1.0 recovers the parent exactly, the grid search can only improve or match the parent.", "title": "Damped Holt trend for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "With the steep recent trend (15 to 55 in last 2 weeks), the optimal phi from grid search should be < 1.0, and the damped forecast should be strictly below the pure Holt forecast L+2T, confirming the damping branch is active and reduces over-extrapolation."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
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
