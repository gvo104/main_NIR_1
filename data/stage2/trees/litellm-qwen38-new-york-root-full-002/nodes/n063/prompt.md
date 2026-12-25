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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "Fitting a local linear trend to the 3-5 observations nearest the annual analogue date and extrapolating to the target captures the seasonal trajectory (rising/falling phase), improving long-lag forecasts where the single analogue point ignores the direction of the seasonal curve.", "implementation_instructions": "1. For long lags (h>8): compute analogue_target = target_end_date - 364d. 2. Find the 5 observations in history nearest to analogue_target (by calendar distance). 3. If ≥3 points exist within ±21 days of analogue_target: fit OLS linear regression of admissions on (date - analogue_target).days. Extrapolate to (target_end_date - 364d) offset, i.e., predict at x = (target_end_date - analogue_target).days (which is 0 since target_end_date - 364d ≈ analogue_target, so the prediction is the intercept). Actually, the correct approach: fit y = a + b*x where x = (obs_date - analogue_target).days for the nearby points. Then predict at x = 0 (the analogue date itself gives the intercept). Since we want the value AT the target (which corresponds to the analogue date), the intercept IS the trend-adjusted estimate. Alternatively, if we want to extrapolate slightly: the target maps to the analogue date, so the trend-adjusted value is simply the fitted value at x=0 (the intercept). Blend: prediction = 0.5 * intercept + 0.5 * y_closest (the single closest observation). 4. If fewer than 3 points within ±21d, fall back to the parent's single analogue. 5. Clip to ≥0, ensure finite. 6. Short-lag logic remains unchanged from the parent.", "rationale": "In the long_lag case, the analogue is 2023-11-18 with value 123. If admissions were rising through November 2023, the true mid-November 2024 value likely exceeds 123. The parent's single-point analogue discards this local trend information available in the history.", "title": "Local trend extrapolation around analogue for long lags", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Forecast is finite and nonnegative; the trend-adjusted long-lag prediction equals 0.5*(OLS intercept from nearby points around 2023-11-18) + 0.5*123, which will differ from the raw analogue of 123 if a local slope is detected."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 259.7565594370323. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-Holt Trend Blend for weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), blend the multiplicative seasonal ratio
forecast with Holt's DEX trend extrapolation at 0.6/0.4 weights. The ratio
component captures multiplicative interannual variation in flu severity, while
the Holt component preserves within-season momentum that the pure ratio discards.
On origins with accelerating trends, the Holt component compensates for the
ratio's tendency to under- or over-shoot when the seasonal shape is changing.

For long lags (h > 8), uses the annual analogue alone.

Fallback: If LY_current < 10 or LY_current_diff > 21d (ratio not computable),
falls back to 0.5 * holt_fc + 0.5 * analogue.

Applicability: Best when lag is short (h <= 8), same-period-last-year
observations exist within a reasonable distance, and LY_current is sufficiently
large (>= 10). The Holt blend adds robustness when seasonal shape is evolving.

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


def find_closest_idx(dates, target_date):
    """Find index in dates closest to target_date. Returns (idx, min_diff_days)."""
    date_diffs = np.abs((dates - target_date).total_seconds()) / 86400.0
    idx = int(np.argmin(date_diffs))
    return idx, date_diffs[idx]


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
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        idx, _ = find_closest_idx(dates, analogue_target)
        prediction = max(y[idx], 0.0)

    else:
        # Short lag: Ratio-Holt Trend Blend
        # (a) Compute multiplicative ratio forecast
        ly_current_target = last_obs_date - pd.Timedelta(days=364)
        ly_current_idx, ly_current_diff = find_closest_idx(dates, ly_current_target)
        ly_current_val = y[ly_current_idx]

        ly_target_target = target_end_date - pd.Timedelta(days=364)
        ly_target_idx, ly_target_diff = find_closest_idx(dates, ly_target_target)
        ly_target_val = y[ly_target_idx]

        current_obs = y[-1]

        ratio_fc = None
        if ly_current_val >= 10 and ly_current_diff <= 21.0:
            ratio = current_obs / ly_current_val
            ratio_fc = ly_target_val * ratio

        # (b) Fit Holt's DEX via grid search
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

        holt_fc = holt_forecast_h(y, best_alpha, best_beta, h)

        # (c) or (d) Blend
        if ratio_fc is not None:
            # Main mechanism: 0.6 * ratio + 0.4 * holt
            prediction = 0.6 * ratio_fc + 0.4 * holt_fc
        else:
            # Fallback: 0.5 * holt + 0.5 * analogue
            analogue_target = target_end_date - pd.Timedelta(days=364)
            idx, min_diff_days = find_closest_idx(dates, analogue_target)

            if min_diff_days > 21.0:
                prediction = holt_fc
            else:
                prediction = 0.5 * holt_fc + 0.5 * y[idx]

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
