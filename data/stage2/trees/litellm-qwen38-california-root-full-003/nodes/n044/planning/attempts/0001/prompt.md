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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 839.6479389901948, "summary": "A parametric model with annual and semi-annual sinusoidal components plus linear trend captures the seasonal shape and predicts well at any target date, even when recent data is stale. | Harmonic Regression with Annual Sinusoidal Cycle for weekly California influenza\nhospital admissions forecasting.\n\nModel: y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)\n              + b4*sin"}, {"node_id": "n009", "status": "PASS", "mae": 436.27131634148066, "summary": "Holt-Winters jointly estimates level, trend, and 52-week seasonal components via local exponential smoothing. Unlike the harmonic model's global sinusoid, it adapts the seasonal shape to recent hist | Holt-Winters additive seasonal exponential smoothing (period=52) for weekly\nCalifornia influenza hospital admissions forecasting.\n\nModel: Exponential smoothing with additive damped trend and additiv"}, {"node_id": "n021", "status": "PASS", "mae": 475.6192286640332, "summary": "For long-lag origins (161-203 days) where n < 104 and HW cannot be fit, the parent's fallback uses a single observation closest to target-364d. With 83 rows spanning ~1.6 seasons, observations from  | Recency-weighted multi-year seasonal lookup for long-lag origins, with\nHolt-Winters additive seasonal exponential smoothing (period=52) for\nsufficient-history origins.\n\nPrimary mechanism (n < 104 or"}, {"node_id": "n044", "status": "PASS", "mae": 509.6819912808673, "summary": "When last_date is 7-21 days before target (28 of 35 origins), latest admissions and the prior-year ratio over the same calendar gap are more responsive than Holt-Winters. Forecast latest value * pri | YoY seasonal ratio for short-lag origins (7-21 days), with Holt-Winters\nand multi-year seasonal lookup as fallbacks.\n\nPrimary mechanism (7 <= target_lag_days <= 21):\n- v_last = last observed admissi"}]
```

# Selected parent result

```json
{"mae": 509.6819912808673, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
YoY seasonal ratio for short-lag origins (7-21 days), with Holt-Winters
and multi-year seasonal lookup as fallbacks.

Primary mechanism (7 <= target_lag_days <= 21):
- v_last = last observed admissions value
- v_pt = admissions on the date closest to (target_end_date - 364 days), within 21 days
- v_pl = admissions on the date closest to (last_date - 364 days), within 21 days
- If v_pl > 0: prediction = v_last * clip(v_pt / v_pl, 0.5, 3.0)
- If v_pl <= 0 and v_pt > 0: prediction = v_pt
- Rationale: When the last observation is only 1-3 weeks before the target,
  the prior-year ratio over the same calendar gap is more responsive than
  Holt-Winters, especially when the current season is rising or falling
  faster than the historical average.

Fallback (target_lag_days outside 7-21, or YoY ratio produces no finite value):
1. Holt-Winters additive 52-week seasonal, damped trend (if n >= 104)
2. Recency-weighted multi-year seasonal lookup (k=1,2,3, weights exp(-0.5*k))
3. Overall mean

All predictions clipped to finite nonnegative values.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(dates, y, anchor_date, max_days=21):
    """
    Find the admissions value on the date closest to anchor_date,
    provided it is within max_days. Returns None if no observation
    is within the window.
    """
    date_diffs = np.abs((dates - anchor_date).days).values
    min_diff = np.min(date_diffs)
    if min_diff > max_days:
        return None
    idx = int(np.argmin(date_diffs))
    return float(y[idx])


def multi_year_seasonal_lookup(dates, y, target_end_date):
    """
    For each year offset k=1,2,3, find observations within ±21 days of
    target_end_date - k*364. Weight each by exp(-0.5*k).
    Return the weighted average, or None if no observations found.
    """
    values = []
    weights = []

    for k in range(1, 4):
        anchor_date = target_end_date - pd.Timedelta(days=364 * k)
        date_diffs = np.abs((dates - anchor_date).days).values
        mask = date_diffs <= 21
        if np.any(mask):
            w_k = np.exp(-0.5 * k)
            for i in np.where(mask)[0]:
                values.append(y[i])
                weights.append(w_k)

    if not values:
        return None

    values = np.array(values)
    weights = np.array(weights)
    total_weight = np.sum(weights)
    if total_weight == 0:
        return None
    return float(np.sum(values * weights) / total_weight)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date (defensive filter)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days

    prediction = None

    # Primary: YoY seasonal ratio for short lags (7-21 days)
    if 7 <= target_lag_days <= 21:
        v_last = float(y[-1])

        # v_pt: admissions closest to target_end_date - 364 days
        anchor_pt = target_end_date - pd.Timedelta(days=364)
        v_pt = find_closest_value(dates, y, anchor_pt, max_days=21)

        # v_pl: admissions closest to last_date - 364 days
        anchor_pl = last_date - pd.Timedelta(days=364)
        v_pl = find_closest_value(dates, y, anchor_pl, max_days=21)

        if v_pt is not None and v_pl is not None:
            if v_pl > 0:
                ratio = v_pt / v_pl
                ratio = float(np.clip(ratio, 0.5, 3.0))
                prediction = v_last * ratio
            elif v_pt > 0:
                prediction = v_pt

    # Fallback 1: Holt-Winters if n >= 104
    if prediction is None or not np.isfinite(prediction):
        if n >= 104:
            try:
                from statsmodels.tsa.holtwinters import ExponentialSmoothing

                target_lag_weeks = max(1, round(target_lag_days / 7))
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    damped_trend=True,
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                forecast = fitted.forecast(target_lag_weeks)
                prediction = float(forecast[-1])
            except Exception:
                prediction = None

    # Fallback 2: recency-weighted multi-year seasonal lookup
    if prediction is None or not np.isfinite(prediction):
        prediction = multi_year_seasonal_lookup(dates, y, target_end_date)

    # Fallback 3: overall mean
    if prediction is None or not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 436.27131634148066, "node_id": "n009"}, {"mae": 475.6192286640332, "node_id": "n021"}, {"mae": 509.6819912808673, "node_id": "n044"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
