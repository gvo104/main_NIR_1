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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 532.7142857142857, "summary": "Same calendar week last year provides a direct seasonal reference; most accurate when no recent in-season data exists (long lag) and a reasonable baseline in short lag. | Annual Analogue (same week last year) forecasting for NY influenza hospital admissions.\n\nMechanism: Compute ref_date = target_end_date - 364 days. Find the row in history\nwhose date is closest to re"}, {"node_id": "n005", "status": "PASS", "mae": 515.1, "summary": "For long-lag origins, averaging the same calendar-week value across all available years in history (not just last year) reduces variance from year-to-year fluctuation and provides a more stable seas | Multi-year seasonal average for long-lag forecasting of NY influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (lag_days <= 28): forecast = mean of last 3 rows.\n- For long-lag origins"}, {"node_id": "n013", "status": "PASS", "mae": 349.74285714285713, "summary": "For long-lag origins (lag > 28 days), using only the most recent year's same-calendar-week value (k=1) as the forecast is more accurate than averaging across multiple years because epidemic intensit | Single-year seasonal reference for long-lag forecasting of NY influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (lag_days <= 28): forecast = last row's admissions (persistence).\n- F"}, {"node_id": "n028", "status": "PASS", "mae": 316.6691613055528, "summary": "During the rising phase of the influenza season, pure persistence underestimates the next week because the epidemic is accelerating. Scaling the same-week-last-year value by the ratio of the current | Ratio-scaled seasonal reference for short-lag forecasting of NY influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (lag_days <= 28):\n  1. Compute ref_target = target_end_date - 364 d"}]
```

# Selected parent result

```json
{"mae": 316.6691613055528, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Ratio-scaled seasonal reference for short-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Compute ref_target = target_end_date - 364 days. Find the row in history closest to ref_target within ±14 days; call its value seasonal_ref.
  2. Compute ref_recent = last_observed_date - 364 days. Find the row closest to ref_recent within ±14 days; call its value last_year_recent.
  3. If both found and last_year_recent > 0: ratio = last_value / last_year_recent. If 0.1 <= ratio <= 3.0: forecast = seasonal_ref * ratio. Else: forecast = last_value (persistence fallback).
  4. If either reference not found: forecast = last_value (persistence fallback).
- For long-lag origins (lag_days > 28): single-year seasonal reference with median fallback (same as parent).

Applicability: During the rising or falling phase of the influenza season, pure persistence underestimates or overestimates the next week. Scaling the same-week-last-year value by the ratio of the current recent observation to last year's value at the same calendar point captures year-to-year intensity while preserving seasonal shape.

Deviation from parent: The parent uses pure persistence for short-lag origins. This implementation adds a ratio-scaled seasonal reference that captures the seasonal trajectory while adjusting for year-to-year intensity differences.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the row in df closest to target_date within tolerance_days. Returns the admissions value or None."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = date_diffs[mask].idxmin()
        return float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short lag: ratio-scaled seasonal reference
        # Step 1: Find seasonal_ref (same week last year as target)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_ref = find_closest(df, ref_target, tolerance_days=14)

        # Step 2: Find last_year_recent (same week last year as last observation)
        ref_recent = last_observed_date - pd.Timedelta(days=364)
        last_year_recent = find_closest(df, ref_recent, tolerance_days=14)

        # Step 3 & 4: Apply ratio scaling or fallback
        if (
            seasonal_ref is not None
            and last_year_recent is not None
            and last_year_recent > 0
        ):
            ratio = last_value / last_year_recent
            if 0.1 <= ratio <= 3.0:
                forecast = seasonal_ref * ratio
            else:
                forecast = last_value  # persistence fallback
        else:
            forecast = last_value  # persistence fallback
    else:
        # Long lag: single-year seasonal reference (k=1)
        ref = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback: overall median
            forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
