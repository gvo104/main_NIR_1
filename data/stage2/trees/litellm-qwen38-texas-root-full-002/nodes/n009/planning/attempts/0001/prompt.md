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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 360.65487021755996, "summary": "For long_lag, current data are far before target; the previous year's same calendar window predicts November, scaled by latest current level relative to previous year's corresponding spring level. | Prior-year seasonal analogue with latest-level ratio for weekly Texas influenza\nhospital admissions forecasting.\n\nMechanism:\n- Find the previous year's value at the target calendar date (target_anch"}, {"node_id": "n009", "status": "PASS", "mae": 380.2322735154522, "summary": "The parent uses a single prior-year data point for both the target anchor and the ratio denominator. Averaging over a ±14-day window around each anchor date reduces sensitivity to single-week anomal | Windowed multi-point seasonal ratio for weekly Texas influenza hospital\nadmissions forecasting.\n\nMechanism:\n- Compute target_ref = target_end_date - 365 days (try 364, 366 if no rows\n  within ±14 da"}]
```

# Selected parent result

```json
{"mae": 380.2322735154522, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Windowed multi-point seasonal ratio for weekly Texas influenza hospital
admissions forecasting.

Mechanism:
- Compute target_ref = target_end_date - 365 days (try 364, 366 if no rows
  within ±14 days of that date).
- Compute recent_ref = last_date - 365 days (try 364, 366 similarly).
- target_window = all history rows within ±14 days of target_ref.
- recent_window = all history rows within ±14 days of recent_ref.
- target_value = mean(target_window.admissions) if non-empty, else 28-day
  median fallback around target_end_date - 365.
- ratio = latest_admission / mean(recent_window.admissions), clipped to
  [0.1, 5.0]; if recent_window is empty or mean is 0, ratio = 1.0.
- prediction = max(0, target_value * ratio).

Applicability:
- Works for both short-lag and long-lag forecast origins.
- Averaging over a ±14-day window around each anchor date reduces sensitivity
  to single-week anomalies and produces a more robust seasonal level estimate,
  particularly when the seasonal peak is broad (as in Texas influenza where
  admissions span multiple weeks near the peak).

No material deviations from the plan.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows <= target_end_date (safety; dates should already comply)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Step 3: Find target_ref by trying offsets 365, 364, 366
        # Use the first offset that yields a non-empty ±14-day window
        target_window = pd.DataFrame()
        for offset in (365, 364, 366):
            candidate = target_end_date - pd.Timedelta(days=offset)
            window = df[
                (df["date"] >= candidate - pd.Timedelta(days=14))
                & (df["date"] <= candidate + pd.Timedelta(days=14))
            ]
            if not window.empty:
                target_window = window
                break

        # Step 3 (continued): Find recent_ref by trying offsets 365, 364, 366
        recent_window = pd.DataFrame()
        for offset in (365, 364, 366):
            candidate = last_date - pd.Timedelta(days=offset)
            window = df[
                (df["date"] >= candidate - pd.Timedelta(days=14))
                & (df["date"] <= candidate + pd.Timedelta(days=14))
            ]
            if not window.empty:
                recent_window = window
                break

        # Step 5 & 9: Determine target_value
        if not target_window.empty:
            target_value = float(target_window["admissions"].mean())
        else:
            # Fallback: 28-day median around target_end_date - 365
            ref_date = target_end_date - pd.Timedelta(days=365)
            fallback_window = df[
                (df["date"] >= ref_date - pd.Timedelta(days=28))
                & (df["date"] <= ref_date + pd.Timedelta(days=28))
            ]
            if not fallback_window.empty:
                target_value = float(fallback_window["admissions"].median())
            else:
                target_value = float(df["admissions"].median())

        # Steps 6 & 7: Compute ratio
        if not recent_window.empty:
            recent_mean = float(recent_window["admissions"].mean())
            if recent_mean > 0:
                ratio = latest_admission / recent_mean
                ratio = float(np.clip(ratio, 0.1, 5.0))
            else:
                ratio = 1.0
        else:
            ratio = 1.0

        # Step 8: Compute prediction
        prediction = target_value * ratio

        # Step 10: Clip to nonnegative
        prediction = max(0.0, float(prediction))

    # Step 11: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
