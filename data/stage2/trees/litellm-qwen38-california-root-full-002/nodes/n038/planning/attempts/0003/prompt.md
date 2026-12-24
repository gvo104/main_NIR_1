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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 567.4522448979592, "summary": "During the rising phase of flu season (Oct-Jan), a linear trend fitted to the last 6 weekly observations extrapolates 1-2 weeks ahead to capture accelerating admissions. Expected to outperform naive | Linear Trend Extrapolation on Recent Weeks for weekly California influenza\nhospital admissions.\n\nMechanism: When the gap between the last observation and target_end_date is\n<= 28 days and at least 3"}, {"node_id": "n008", "status": "PASS", "mae": 465.63194285714286, "summary": "Applying a damping factor φ=0.7 to the trend slope reduces over-extrapolation during volatile flu-season weeks. The full trend (parent) overshoots because week-to-week noise inflates the fitted slop | Damped Linear Trend Extrapolation for weekly California influenza\nhospital admissions.\n\nMechanism: When the gap between the last observation and target_end_date is\n<= 28 days and at least 3 observat"}, {"node_id": "n018", "status": "PASS", "mae": 399.87022843804834, "summary": "During the rising phase of flu season the damped linear trend underestimates acceleration because it fits a straight line to a convex curve. The seasonal ratio from the previous year (target_analogu | Seasonal Ratio Blend for Short-Lag Forecasting of Weekly California\nInfluenza Hospital Admissions.\n\nMechanism: When the gap between the last observation and target_end_date is\n<= 28 days and at leas"}, {"node_id": "n038", "status": "PASS", "mae": 419.23191712991854, "summary": "For the 7 long-lag origins (gaps 161-203 days), the single-point annual analogue is noisy. Using a distance-weighted average of all observations within 21 days of the target's annual analogue date r | Windowed Multi-Point Seasonal Analogue for Long-Lag Forecasts of Weekly\nCalifornia Influenza Hospital Admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days, n >= 3): Blend 50/50 of damped linear trend"}]
```

# Selected parent result

```json
{"mae": 419.23191712991854, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Windowed Multi-Point Seasonal Analogue for Long-Lag Forecasts of Weekly
California Influenza Hospital Admissions.

Mechanism:
- Short-lag (gap <= 28 days, n >= 3): Blend 50/50 of damped linear trend
  and seasonal ratio (inherited from parent).
- Long-lag (gap > 28 days): Use a distance-weighted average of all
  observations within 21 days of the target's annual analogue date
  (target_end_date - 364 days). If observations are also available within
  21 days of the two-year analogue (target_end_date - 728 days), blend
  0.7 * recent_analogue + 0.3 * older_analogue.

Rationale: For the 7 long-lag origins (gaps 161-203 days), the single-point
annual analogue is noisy. Using a distance-weighted average of all
observations within 21 days of the target's annual analogue date reduces
variance from week-to-week fluctuation, capturing the seasonal level more
robustly than a single point.

Fallback: If no observations exist in either analogue window, use the mean
of the last min(4, n) observations.

The forecast is clipped to nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=14):
    """Find the observation closest to target_date within max_days.
    Returns the admissions value or None if not found."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[idx])
    return None


def windowed_analogue(df, target_analogue_date, window_days=21):
    """Compute inverse-distance-weighted average of observations within
    window_days of target_analogue_date.
    weight_i = 1 / (1 + |date_i - target_analogue_date| in days)
    Returns None if no observations found in the window."""
    mask = (df["date"] - target_analogue_date).abs() <= pd.Timedelta(days=window_days)
    subset = df[mask]
    if len(subset) == 0:
        return None
    distances = (
        subset["date"] - target_analogue_date
    ).abs().dt.total_seconds() / 86400.0
    weights = 1.0 / (1.0 + distances)
    values = subset["admissions"].values.astype(float)
    return float(np.sum(weights * values) / np.sum(weights))


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Short-lag: blend damped trend with seasonal ratio
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
        else:
            b = Sxy / Sxx

        y_last = y[-1]
        h = gap_days / 7.0
        phi = 0.7

        if phi == 1.0:
            damped_trend = y_last + b * h
        else:
            damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)
            damped_trend = y_last + b * damped_sum

        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        last_obs_analogue_date = last_date - pd.Timedelta(days=364)

        target_analogue = find_closest_obs(df, target_analogue_date, max_days=14)
        last_obs_analogue = find_closest_obs(df, last_obs_analogue_date, max_days=14)

        if (
            target_analogue is not None
            and last_obs_analogue is not None
            and last_obs_analogue > 0
        ):
            seasonal_forecast = y_last * (target_analogue / last_obs_analogue)
        else:
            seasonal_forecast = damped_trend

        forecast = 0.5 * damped_trend + 0.5 * seasonal_forecast
    else:
        # Long-lag: windowed multi-point seasonal analogue
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        forecast_recent = windowed_analogue(df, target_analogue_date, window_days=21)

        target_analogue2_date = target_end_date - pd.Timedelta(days=728)
        forecast_older = windowed_analogue(df, target_analogue2_date, window_days=21)

        if forecast_recent is not None and forecast_older is not None:
            forecast = 0.7 * forecast_recent + 0.3 * forecast_older
        elif forecast_recent is not None:
            forecast = forecast_recent
        elif forecast_older is not None:
            forecast = forecast_older
        else:
            k = min(4, n)
            forecast = float(df["admissions"].iloc[-k:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"message": "invalid direction fields", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
