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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 437.5027941426551, "summary": "Primary signal: ratio of current season's recent level to last year's same period, applied to last year's target value. Expected effect: adjusts the annual analogue for year-to-year intensity differ | Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions\n     (last_year_same"}, {"node_id": "n008", "status": "PASS", "mae": 373.8114285714286, "summary": "For short-lag origins (14-day gap), the last observation is highly predictive and the seasonal ratio adds noise (parent worse than baseline). For long-lag origins (161-203 day gap), the last observa | Lag-aware blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json.\n  2. Compute last_obs (last row) and target_en"}, {"node_id": "n018", "status": "PASS", "mae": 371.8142857142857, "summary": "When recent observations are highly volatile (CV > 0.5), the last observation is a less reliable predictor and the seasonal analogue should carry more weight. Expected effect: reduces MAE on short-l | Volatility-adaptive blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json.\n  2. Compute lag_days = (target_end_"}, {"node_id": "n038", "status": "PASS", "mae": 372.872, "summary": "Averaging all rows within ±14 days of the seasonal target date reduces noise from a single anomalous week, improving the seasonal analogue's reliability. Expected effect: lower MAE on origins where  | Seasonal window average blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json.\n  2. Compute lag_days = (target_"}]
```

# Selected parent result

```json
{"mae": 372.872, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal window average blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Compute seasonal_target = target_end_date - 364 days.
  4. Find all rows where |date - seasonal_target| <= 14 days.
     - If count >= 1: seasonal_analogue_val = mean of admissions in those rows.
       seasonal_gap = minimum |date - seasonal_target| among those rows.
     - If count == 0: fall back to single closest row (parent behavior).
       seasonal_gap = distance to that single closest row.
     - If no rows at all: forecast = last_obs_val (pure persistence).
  5. Alpha logic (same as parent):
     - Short-lag (lag_days <= 28): compute CV of last min(4, len) values.
       If CV > 0.5, alpha = 0.5; else alpha = 0.8.
     - Long-lag (lag_days > 28): alpha = 0.2.
  6. If seasonal_gap > 21 days: forecast = last_obs_val (pure persistence).
     Else: forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val.
  7. Clip to [0, inf). Write to ./working/prediction.json.

Applicability: Both short-lag and long-lag origins.
The key improvement over the parent is averaging all rows within a ±14-day window
around the seasonal target date, rather than using a single closest row. This
reduces noise from a single anomalous week and provides a more stable seasonal
level estimate.

Control check trace:
  target_end_date = 2024-11-23, seasonal_target = 2023-11-25
  Rows within ±14 days: 2023-11-11 (462), 2023-11-25 (701)
  seasonal_analogue_val = (462 + 701) / 2 = 581.5
  seasonal_gap = 0 (exact match on 2023-11-25)
  last_obs = 347 (2024-11-09), lag_days = 14 (short-lag)
  Recent 4: [135, 113, 101, 347], mean=174, std≈100.6, CV≈0.578 > 0.5
  alpha = 0.5
  forecast = 0.5 * 347 + 0.5 * 581.5 = 464.25
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: fewer than 2 rows
    if len(df) < 2:
        forecast = float(df.iloc[-1]["admissions"]) if len(df) == 1 else 0.0
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 3: Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Step 4: Find seasonal window average
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()

    # Find all rows within ±14 days of seasonal_target
    window_mask = date_diffs <= pd.Timedelta(days=14)
    window_rows = df[window_mask]

    if len(window_rows) >= 1:
        seasonal_analogue_val = float(window_rows["admissions"].mean())
        # seasonal_gap is the minimum distance among rows in the window
        seasonal_gap = int((window_rows["date"] - seasonal_target).abs().min().days)
    else:
        # Fall back to single closest row (parent behavior)
        idx = date_diffs.idxmin()
        seasonal_analogue_val = float(df.loc[idx, "admissions"])
        seasonal_gap = int(date_diffs.min().days)

    # Step 5: Determine alpha based on lag and volatility
    if lag_days <= 28:
        # Short-lag: volatility-adaptive alpha
        n_vals = min(4, len(df))
        recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
        if len(recent_values) >= 2 and np.mean(recent_values) > 0:
            cv = np.std(recent_values) / np.mean(recent_values)  # population std
            if cv > 0.5:
                alpha = 0.5
            else:
                alpha = 0.8
        else:
            alpha = 0.8
    else:
        # Long-lag: fixed alpha
        alpha = 0.2

    # Step 6: Compute forecast
    if seasonal_gap > 21:
        # No reliable seasonal analogue, use pure persistence
        forecast = last_obs_val
    else:
        forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Step 7: Ensure finite and nonnegative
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
