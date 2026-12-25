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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 567.4522448979591, "summary": "In the short-lag regime, the most recent 6 weekly observations follow a locally linear trend that can be extrapolated 1-2 weeks forward to the target date. | Recent Linear Trend Extrapolation for weekly California influenza hospital admissions.\n\nMechanism: Fit OLS to the last 6 observations (x = 0..5), extrapolate to\ntarget_end_date using the calendar-da"}, {"node_id": "n007", "status": "PASS", "mae": 900.3257142857143, "summary": "Averaging all observations within ±14 days of the same-week-last-year date reduces single-week stochastic noise in the seasonal anchor, producing a more stable forecast. Expected to improve MAE on b | Multi-Week Seasonal Average for weekly California influenza hospital admissions.\n\nMechanism: Compute the same-week-last-year date (target_end_date - 364 days).\nCollect all observations whose date fa"}, {"node_id": "n017", "status": "PASS", "mae": 516.0285714285715, "summary": "For origins with 161-203 day gaps, recent spring observations do not cover the target flu-season week, so the exact same-week-last-year observation is the strongest released seasonal signal; checkin | Exact same-week-last-year anchor with recent fallback for weekly California\ninfluenza hospital admissions.\n\nMechanism:\n1. Read task.json and history.csv. Parse dates, sort, and retain rows with\n   d"}, {"node_id": "n037", "status": "PASS", "mae": 502.7513488356575, "summary": "Multiplying the last observation by the week-over-week ratio observed at the same calendar position last year captures the typical seasonal acceleration or deceleration, improving forecasts when flu | Seasonal week-over-week ratio adjustment for short-lag origins, with\nsame-week-last-year anchor for long-lag origins.\n\nMechanism:\n1. Read task.json and history.csv. Parse dates, sort, and retain row"}]
```

# Selected parent result

```json
{"mae": 502.7513488356575, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal week-over-week ratio adjustment for short-lag origins, with
same-week-last-year anchor for long-lag origins.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort, and retain rows with
   date <= min(issue_date, target_end_date).
2. Compute lag_days = target_end_date - max(retained dates).
3. If lag_days <= 28 (short-lag seasonal ratio branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. Search retained history for val_a (date == target_ly) and
      val_b (date == target_ly - 7 days).
   c. If both exist and val_b > 0: pred = last_obs * (val_a / val_b).
   d. Fallback: if either date is missing or val_b == 0, use persistence
      (last_obs).
4. If lag_days > 28 (long-lag seasonal anchor branch, same as parent):
   a. Compute target_ly = target_end_date - 364 days.
   b. If any retained row has date exactly equal to target_ly, write the
      median of its admissions.
   c. If no exact date, collect retained rows within ±14 days of target_ly
      and write their median.
   d. If that set is empty, write the admission value of the retained row
      closest to target_ly.

Applicability: For short-lag origins (14-day gap), the last observation is
close to the target but may be in a growth/decay phase. The seasonal ratio
from last year's same calendar position captures the typical week-over-week
change expected at that time of year, improving over pure persistence.

Deviation from parent: The parent uses pure persistence for lag_days <= 28.
This implementation multiplies the last observation by the year-over-year
week-over-week ratio at the same calendar position, capturing seasonal
acceleration/deceleration. The long-lag branch is unchanged from the parent.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no rows remain ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Compute lag_days ---
    max_date = df["date"].iloc[-1]
    lag_days = (target_end_date - max_date).days

    last_obs = float(df["admissions"].iloc[-1])

    if lag_days <= 28:
        # --- Short-lag seasonal ratio branch ---
        target_ly = target_end_date - pd.Timedelta(days=364)
        target_ly_prev = target_ly - pd.Timedelta(days=7)

        # Search for exact date matches
        val_a = None  # admissions at target_ly
        val_b = None  # admissions at target_ly - 7 days

        mask_a = df["date"] == target_ly
        if mask_a.any():
            val_a = float(df.loc[mask_a, "admissions"].iloc[0])

        mask_b = df["date"] == target_ly_prev
        if mask_b.any():
            val_b = float(df.loc[mask_b, "admissions"].iloc[0])

        if val_a is not None and val_b is not None and val_b > 0:
            pred = last_obs * (val_a / val_b)
        else:
            # Fallback: persistence
            pred = last_obs
    else:
        # --- Long-lag seasonal anchor branch (same as parent) ---
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Check for exact date match first
        exact_mask = df["date"] == target_ly
        exact_rows = df[exact_mask]

        if len(exact_rows) >= 1:
            pred = float(exact_rows["admissions"].median())
        else:
            # Collect rows within ±14 days of target_ly
            window_start = target_ly - pd.Timedelta(days=14)
            window_end = target_ly + pd.Timedelta(days=14)
            mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            in_window = df[mask]

            if len(in_window) >= 1:
                pred = float(in_window["admissions"].median())
            else:
                # Fallback: single closest observation to target_ly
                diffs = (df["date"] - target_ly).abs()
                idx = diffs.idxmin()
                pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```
