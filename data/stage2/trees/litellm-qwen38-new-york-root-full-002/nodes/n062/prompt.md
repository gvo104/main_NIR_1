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

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "Computing the interannual severity ratio as the median of the last 2-3 weekly ratios (instead of a single-week ratio) reduces noise from volatile weekly admissions, lowering MAE on short-lag origins where individual weeks fluctuate sharply (e.g., 0→5→7→15→55).", "implementation_instructions": "1. Read history.csv and task.json as before. 2. For short lags (h≤8), compute the ratio for each of the last min(3, available) weeks: for week t (t=1..3 back from last obs), find the LY counterpart (date - 364d) within 21 days, and if LY_val≥10, compute ratio_t = obs_t / LY_val_t. 3. If at least 2 valid ratios exist, use the median as the smoothed ratio; otherwise fall back to the single-week ratio. 4. ratio_fc = smoothed_ratio * LY_target_val (as before). 5. Fit Holt's DEX via the same grid search. 6. Blend: prediction = 0.6 * ratio_fc + 0.4 * holt_fc. 7. Fallback: if fewer than 2 valid ratios, use the parent's original single-week ratio logic. If LY_current<10 or diff>21d, use the parent's 0.5/0.5 holt+analogue fallback. 8. For long lags (h>8), keep the parent's annual analogue unchanged. 9. Clip to ≥0, ensure finite.", "rationale": "In the short_lag case, the last 5 observations are 7, 0, 5, 7, 15, 55. The single-week ratio 55/88≈0.625 may overstate the true interannual ratio if 55 is a transient spike. A median over 2-3 weekly ratios smooths this out while preserving the multiplicative seasonal signal.", "title": "Smoothed multiplicative ratio (median of 3-week ratios)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast is finite and nonnegative; the smoothed ratio (median of weekly ratios for these 3 dates vs their LY counterparts) is used in place of the single 55/88 ratio, and the final prediction equals 0.6*(smoothed_ratio*LY_target) + 0.4*holt_fc."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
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
