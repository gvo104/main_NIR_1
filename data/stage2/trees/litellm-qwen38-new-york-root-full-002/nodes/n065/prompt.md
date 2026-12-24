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

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "For h > 8, the last released week is the only current-year signal. Scaling the prior-year target by a capped current/LY-last-week ratio and blending it with the raw anchor should improve the 7 long-lag origins when interannual severity differs, while the 0.5-2.0 cap and 50/50 blend prevent extreme overreaction.", "implementation_instructions": "Use ./input/history.csv and ./input/task.json. Sort by date; y admissions, target_end_date, last_obs_date. h = max(1, round((target_end_date - last_obs_date).days / 7.0)). For h <= 8: fit Holt DEX on all available y with alpha [0.1,0.3,0.5,0.7,0.9], beta [0.01,0.05,0.1,0.3,0.5], minimizing one-step-ahead MAE on last 20%; forecast h. Anchor = closest to target_end_date - 364d, else -728d within 21d. If anchor exists, prediction = 0.5 * holt_fc + 0.5 * anchor; else holt_fc; if len(y) < 4, holt_fc = max(y[-1], 0). For h > 8: raw_anchor = closest observation to target_end_date - 364d, else target_end_date - 728d, else median(last 12 weeks). current = y[-1]; ly_current = closest observation to last_obs_date - 364d. If ly_current exists within 21 days and ly_current >= 5, ratio = current / ly_current, capped_ratio = min(max(ratio, 0.5), 2.0), adjusted = raw_anchor * capped_ratio, prediction = 0.5 * raw_anchor + 0.5 * adjusted. If the denominator is zero or too small, or ly_current is missing, use raw_anchor; if raw_anchor is missing, use max(y[-1], 0). Clip finite nonnegative and write.", "rationale": "long_lag shows last observation 2024-04-27 = 163 and same-week last year 2023-04-29 = 37, but the parent long-lag uses only 2023-11-18 = 123 and discards the current-year relative level.", "title": "Capped long-lag interannual adjustment", "check": {"case_id": "long_lag", "observation_dates": ["2023-04-29", "2023-11-18", "2024-04-27"], "expected": "h = 29; long-lag branch; raw anchor 2023-11-18 = 123, ratio 163 / 37 capped to 2.0, adjusted 246; prediction = 0.5 * 123 + 0.5 * 246 = 184.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 394.20546601099454. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Smoothed Multi-Week Seasonal Ratio for weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), instead of using a single-week ratio
(current_obs / ly_current_val), we smooth by averaging the last 3 observations
divided by the mean of the 3 corresponding last-year observations. This reduces
forecast variance when the last observation is an outlier relative to surrounding
weeks.

For long lags (h > 8): uses the annual analogue alone.

Fallback hierarchy:
  1. Smoothed 3-week ratio (main mechanism)
  2. If ly_mean < 10 or any ly_i < 5: fall back to single-week ratio
  3. If single-week ratio also fails (ly_current < 10 or diff > 21): Holt + analogue blend

Applicability: Best when lag is short (h <= 8), same-period-last-year observations
exist within a reasonable distance, and the 3-week last-year mean is sufficiently
large (>= 10).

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
        # Short lag: smoothed multi-week seasonal ratio
        # Step (a): Take the last 3 observations
        if len(y) >= 3:
            recent_3 = y[-3:]
            recent_dates = dates[-3:]
            recent_mean = np.mean(recent_3)
        else:
            recent_mean = y[-1]
            recent_dates = dates[-1:]

        # Step (b): For each of the last 3 dates, find closest obs to (di - 364 days)
        ly_values = []
        ly_diffs = []
        for di in recent_dates:
            ly_target_date = di - pd.Timedelta(days=364)
            idx, diff = find_closest_idx(dates, ly_target_date)
            ly_values.append(y[idx])
            ly_diffs.append(diff)

        ly_values = np.array(ly_values)
        ly_mean = np.mean(ly_values)

        # Step (c): Check validity of smoothed ratio
        smoothed_ratio_valid = (
            ly_mean >= 10.0
            and np.all(ly_values >= 5.0)
            and np.all(np.array(ly_diffs) <= 21.0)
        )

        if smoothed_ratio_valid:
            # Step (d): smoothed_ratio = recent_mean / ly_mean
            smoothed_ratio = recent_mean / ly_mean

            # Step (e): Find ly_target (closest obs to target_end_date - 364d)
            ly_target_target = target_end_date - pd.Timedelta(days=364)
            ly_target_idx, ly_target_diff = find_closest_idx(dates, ly_target_target)
            ly_target_val = y[ly_target_idx]

            prediction = ly_target_val * smoothed_ratio
        else:
            # Fallback to parent's single-week ratio
            ly_current_target = last_obs_date - pd.Timedelta(days=364)
            ly_current_idx, ly_current_diff = find_closest_idx(dates, ly_current_target)
            ly_current_val = y[ly_current_idx]

            ly_target_target = target_end_date - pd.Timedelta(days=364)
            ly_target_idx, ly_target_diff = find_closest_idx(dates, ly_target_target)
            ly_target_val = y[ly_target_idx]

            current_obs = y[-1]

            if ly_current_val >= 10 and ly_current_diff <= 21.0:
                # Single-week ratio
                ratio = current_obs / ly_current_val
                prediction = ly_target_val * ratio
            else:
                # Final fallback: Holt's DEX + analogue blend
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
