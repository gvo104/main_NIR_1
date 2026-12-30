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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 437.5027941426551, "summary": "Primary signal: ratio of current season's recent level to last year's same period, applied to last year's target value. Expected effect: adjusts the annual analogue for year-to-year intensity differ | Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions\n     (last_year_same"}, {"node_id": "n009", "status": "PASS", "mae": 742.4886352047546, "summary": "The parent's single-week ratio is noisy. Using the median of 4-8 week-over-year ratios reduces variance. Using a window average (±3 weeks) for the seasonal target instead of a single point further r | Robust multi-week median ratio with seasonal window average for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute seasonal window: find all rows within ±21 days of (target_end_d"}]
```

# Selected parent result

```json
{"mae": 742.4886352047546, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Robust multi-week median ratio with seasonal window average for weekly Florida influenza hospital admissions.

Mechanism:
  1. Compute seasonal window: find all rows within ±21 days of (target_end_date - 364d).
     If any exist, seasonal_target = mean of their admissions; else seasonal_target = None.
  2. Compute ratio pairs: for each of the last min(8, len(df)) rows, find the row closest
     to (row.date - 364d) within 14 days. If found and its value > 0, compute
     ratio_i = row.admissions / counterpart.admissions.
  3. If at least 3 valid ratio pairs: ratio = median(ratio_pairs), capped to [0.3, 3.0].
     If fewer than 3: ratio = 1.0.
  4. If seasonal_target is None: forecast = last_obs_val.
     Else: forecast = seasonal_target * ratio.

Applicability: Works for both short-lag and long-lag origins. The multi-week median
ratio reduces variance compared to the parent's single-week ratio, and the seasonal
window average provides a more robust baseline than a single point.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - seasonal_target_date = 2023-11-18; rows within ±21d exist (e.g. 2023-11-18=652)
    → seasonal_target ≈ 652 (or mean of nearby weeks)
  - Last 8 rows include 2024-04-27(266) whose counterpart 2023-04-29(137) is 1 day away
    → ratio pair ≈ 1.94; other April pairs also > 1
  - Median of ≥3 pairs > 1, capped to [0.3, 3.0]
  - forecast = seasonal_target * ratio > 652  ✓ matches check expectation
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

    last_obs_val = float(df.iloc[-1]["admissions"])

    # Step 1: Compute seasonal window around (target_end_date - 364d)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)
    seasonal_mask = (df["date"] - seasonal_target_date).abs() <= pd.Timedelta(days=21)
    seasonal_rows = df[seasonal_mask]

    if len(seasonal_rows) > 0:
        seasonal_target = float(seasonal_rows["admissions"].mean())
    else:
        seasonal_target = None

    # Step 2: Compute ratio pairs from last min(8, len(df)) rows
    n_ratio_rows = min(8, len(df))
    recent_rows = df.iloc[-n_ratio_rows:]

    ratio_pairs = []
    for _, row in recent_rows.iterrows():
        counterpart_target = row["date"] - pd.Timedelta(days=364)
        date_diffs = (df["date"] - counterpart_target).abs()
        idx = date_diffs.idxmin()
        min_gap = date_diffs.min()

        if min_gap <= pd.Timedelta(days=14):
            counterpart_val = float(df.loc[idx, "admissions"])
            if counterpart_val > 0:
                ratio_i = float(row["admissions"]) / counterpart_val
                ratio_pairs.append(ratio_i)

    # Step 3: Determine ratio
    if len(ratio_pairs) >= 3:
        ratio = float(np.median(ratio_pairs))
        ratio = max(0.3, min(3.0, ratio))
    else:
        ratio = 1.0

    # Step 4: Compute forecast
    if seasonal_target is None:
        forecast = last_obs_val
    else:
        forecast = seasonal_target * ratio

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

# Planning diagnostic
{"path": [{"mae": 407.74285714285713, "node_id": "n000"}, {"mae": 437.5027941426551, "node_id": "n003"}, {"mae": 742.4886352047546, "node_id": "n009"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
