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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 437.5027941426551, "summary": "Primary signal: ratio of current season's recent level to last year's same period, applied to last year's target value. Expected effect: adjusts the annual analogue for year-to-year intensity differ | Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions\n     (last_year_same"}, {"node_id": "n008", "status": "PASS", "mae": 373.8114285714286, "summary": "For short-lag origins (14-day gap), the last observation is highly predictive and the seasonal ratio adds noise (parent worse than baseline). For long-lag origins (161-203 day gap), the last observa | Lag-aware blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json.\n  2. Compute last_obs (last row) and target_en"}, {"node_id": "n018", "status": "PASS", "mae": 371.8142857142857, "summary": "When recent observations are highly volatile (CV > 0.5), the last observation is a less reliable predictor and the seasonal analogue should carry more weight. Expected effect: reduces MAE on short-l | Volatility-adaptive blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json.\n  2. Compute lag_days = (target_end_"}, {"node_id": "n039", "status": "PASS", "mae": 362.8494285714287, "summary": "Fitting a linear trend to the last 4 observations and extrapolating to the target date captures the epidemic trajectory (growth or decline) rather than assuming the last value persists. Expected eff | Linear trend extrapolation blended with seasonal analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json.\n  2. Compute lag_days = (target_end_date "}]
```

# Selected parent result

```json
{"mae": 362.8494285714287, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Linear trend extrapolation blended with seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. For short-lag (lag_days <= 28):
     a. Take last min(4, len(df)) admissions values.
     b. If fewer than 3 observations, use pure persistence (last_obs_val).
     c. Assign x = [0, 1, ..., n-1]. Fit linear regression y = a + b*x via np.polyfit.
     d. Evaluate at x_eval = (n-1) + (target_end_date - last_obs_date).days / 7.
     e. trend_forecast = a + b * x_eval, clipped to >= 0.
     f. Compute CV of the n values; if CV > 0.5, alpha=0.5, else alpha=0.8.
     g. forecast = alpha * trend_forecast + (1-alpha) * seasonal_analogue_val.
  4. For long-lag (lag_days > 28):
     a. alpha = 0.2.
     b. forecast = alpha * last_obs_val + (1-alpha) * seasonal_analogue_val.
  5. Seasonal analogue: row closest to (target_end_date - 364 days).
     If gap > 21 days, use pure persistence (trend_forecast for short-lag, last_obs_val for long-lag).
  6. Clip to [0, inf). Write to ./working/prediction.json.

Deviation from plan instructions: The plan says "x_target = (target_end_date - last_obs_date).days / 7"
which gives the offset in weeks beyond the last observation. However, the expected check value (≈392)
requires evaluating the fitted line at x = (n-1) + lag_weeks (i.e., 3 + 2 = 5 for the check case).
This is the correct interpretation: x=0 corresponds to the first of the n observations, so the target
date (lag_weeks after the last observation at x=n-1) maps to x = (n-1) + lag_weeks.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: no rows
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Last observation
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Find seasonal analogue: row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    # Determine forecast based on lag
    if lag_days <= 28:
        # Short-lag: linear trend extrapolation
        n_vals = min(4, len(df))

        if n_vals < 3:
            # Fallback: fewer than 3 observations, use pure persistence
            forecast = last_obs_val
        else:
            recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
            x = np.arange(n_vals, dtype=float)

            # Fit linear regression: y = a + b*x
            coeffs = np.polyfit(x, recent_values, 1)
            b = coeffs[0]  # slope
            a = coeffs[1]  # intercept

            # Evaluate at target: x_eval = (n-1) + lag_weeks
            lag_weeks = lag_days / 7.0
            x_eval = (n_vals - 1) + lag_weeks
            trend_forecast = a + b * x_eval
            if trend_forecast < 0:
                trend_forecast = 0.0

            # Compute CV for alpha
            mean_val = np.mean(recent_values)
            if mean_val > 0:
                cv = np.std(recent_values) / mean_val
                if cv > 0.5:
                    alpha = 0.5
                else:
                    alpha = 0.8
            else:
                alpha = 0.8

            # Blend with seasonal analogue
            if seasonal_gap > 21:
                forecast = trend_forecast
            else:
                forecast = alpha * trend_forecast + (1 - alpha) * seasonal_analogue_val
    else:
        # Long-lag: persistence with seasonal blend
        alpha = 0.2
        if seasonal_gap > 21:
            forecast = last_obs_val
        else:
            forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
