# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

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

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 286.96091496718896, "summary": "Recent admissions follow a local trend that extrapolates forward. The accelerating upward trend (15→55 in the last two weeks of short_lag) should produce a forecast above the last observed value. Mo | Holt's Double Exponential Smoothing for weekly NY influenza hospital admissions.\n\nMechanism: Fit Holt's level+trend model via grid search on (alpha, beta) minimizing\none-step-ahead MAE on the last 2"}, {"node_id": "n006", "status": "PASS", "mae": 263.66557177020525, "summary": "Blending Holt's trend extrapolation with the annual analogue (same period last year) will reduce MAE on the 28 short-lag origins by incorporating seasonal level information that pure trend extrapola | Holt-Seasonal Blend for weekly NY influenza hospital admissions.\n\nMechanism: For short lags (h <= 8), blend Holt's Double Exponential Smoothing\nextrapolation with the annual analogue (observation cl"}, {"node_id": "n014", "status": "PASS", "mae": 334.0398536576485, "summary": "Scaling last year's target value by this year's relative position (current/LY_current) captures multiplicative interannual variation in flu severity better than the parent's additive 50/50 blend. Wh | Multiplicative Seasonal Ratio for weekly NY influenza hospital admissions.\n\nMechanism: For short lags (h <= 8), compute the ratio of the current observation\nto last year's same-period observation (L"}, {"node_id": "n031", "status": "PASS", "mae": 394.20546601099454, "summary": "Averaging the multiplicative ratio over the last 3 weeks (mean of recent 3 obs divided by mean of corresponding last-year 3 obs) will reduce forecast variance by smoothing single-week noise in the r | Smoothed Multi-Week Seasonal Ratio for weekly NY influenza hospital admissions.\n\nMechanism: For short lags (h <= 8), instead of using a single-week ratio\n(current_obs / ly_current_val), we smooth by"}]
```

# Selected parent result

```json
{"mae": 394.20546601099454, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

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

# Planning diagnostic
{"path": [{"mae": 263.66557177020525, "node_id": "n006"}, {"mae": 334.0398536576485, "node_id": "n014"}, {"mae": 394.20546601099454, "node_id": "n031"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
