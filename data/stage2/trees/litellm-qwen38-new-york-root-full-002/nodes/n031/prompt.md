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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d001", "hypothesis": "Averaging the multiplicative ratio over the last 3 weeks (mean of recent 3 obs divided by mean of corresponding last-year 3 obs) will reduce forecast variance by smoothing single-week noise in the ratio estimate, lowering MAE on origins where the last observation is an outlier relative to the surrounding weeks.", "implementation_instructions": "1. Read history.csv and task.json. Compute h from last_obs_date to target_end_date. 2. For h > 8: use annual analogue (same as parent). 3. For h <= 8: (a) Take the last 3 observations: y[-3], y[-2], y[-1] with dates d1, d2, d3. Compute recent_mean = mean(y[-3:]). (b) For each of d1, d2, d3, find the closest observation to (di - 364 days) in the history. Let these values be ly1, ly2, ly3. Compute ly_mean = mean(ly1, ly2, ly3). (c) Check: if ly_mean < 10 or any of ly1,ly2,ly3 < 5, fall back to the parent's single-week ratio (or Holt+analogue blend if that also fails). (d) smoothed_ratio = recent_mean / ly_mean. (e) Find ly_target (closest obs to target_end_date - 364d). prediction = ly_target_val * smoothed_ratio. 4. Clamp to nonnegative, ensure finite. Fallback: if fewer than 3 observations, use last observation. If ly_mean < 10, use parent's single-week ratio logic. If that also fails, use Holt+analogue blend.", "rationale": "The parent computes ratio = current_obs / ly_current_val using only the single last observation. In the short_lag case, the last observation (55) is much larger than the two preceding weeks (15, 7), making the single-week ratio (55/88=0.625) potentially noisier than a 3-week average ratio would be.", "title": "Smoothed Multi-Week Seasonal Ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The 3-week recent mean is (55+15+7)/3≈25.67, and the smoothed ratio = 25.67/ly_3wk_mean differs from the parent's single-week ratio of 55/88=0.625, so the forecast = 178*smoothed_ratio differs from the parent's 111.25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.0398536576485. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multiplicative Seasonal Ratio for weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), compute the ratio of the current observation
to last year's same-period observation (LY_current), then scale last year's target
value (LY_target) by this ratio. This captures multiplicative interannual variation
in flu severity: when this year is proportionally milder (ratio < 1), the forecast
is correctly lowered below the analogue, whereas a simple average would pull toward
the higher analogue value.

For long lags (h > 8), uses the annual analogue alone (closest observation to
target_end_date - 364 days).

Fallback: If LY_current < 10 (near-zero denominator), falls back to blending
Holt's DEX forecast with the annual analogue (0.5 * holt + 0.5 * analogue).

Applicability: Best when lag is short (h <= 8), same-period-last-year observations
exist within a reasonable distance, and LY_current is sufficiently large (>= 10).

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
        # Short lag: multiplicative seasonal ratio
        # Find LY_current: observation closest to last_obs_date - 364 days
        ly_current_target = last_obs_date - pd.Timedelta(days=364)
        ly_current_idx, ly_current_diff = find_closest_idx(dates, ly_current_target)
        ly_current_val = y[ly_current_idx]

        # Find LY_target: observation closest to target_end_date - 364 days
        ly_target_target = target_end_date - pd.Timedelta(days=364)
        ly_target_idx, ly_target_diff = find_closest_idx(dates, ly_target_target)
        ly_target_val = y[ly_target_idx]

        current_obs = y[-1]

        if ly_current_val >= 10 and ly_current_diff <= 21.0:
            # Main mechanism: multiplicative ratio
            ratio = current_obs / ly_current_val
            prediction = ly_target_val * ratio
        else:
            # Fallback: Holt's DEX + analogue blend (same as parent)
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
