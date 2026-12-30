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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 437.5027941426551, "summary": "Primary signal: ratio of current season's recent level to last year's same period, applied to last year's target value. Expected effect: adjusts the annual analogue for year-to-year intensity differ | Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions\n     (last_year_same"}, {"node_id": "n009", "status": "PASS", "mae": 742.4886352047546, "summary": "The parent's single-week ratio is noisy. Using the median of 4-8 week-over-year ratios reduces variance. Using a window average (±3 weeks) for the seasonal target instead of a single point further r | Robust multi-week median ratio with seasonal window average for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute seasonal window: find all rows within ±21 days of (target_end_d"}, {"node_id": "n020", "status": "PASS", "mae": 416.54285714285714, "summary": "For the 28 released origins with a 14-day lag from the latest released observation to target_end_date, the latest weekly admissions is the most direct available predictor; using it for short lags an | Short-lag persistence with seasonal fallback for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json. Parse dates, sort by date.\n  2. Compute lag_days = (ta"}, {"node_id": "n043", "status": "PASS", "mae": 484.02516556291386, "summary": "The current season's spring level relative to last year's spring captures a year-to-year intensity multiplier. Scaling the robust seasonal median by this ratio (capped to [0.5, 2.0]) adjusts for sea | YoY intensity ratio for long-lag seasonal forecasting of weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json. Parse dates, sort by date.\n  2. Compute lag_da"}]
```

# Selected parent result

```json
{"mae": 484.02516556291386, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
YoY intensity ratio for long-lag seasonal forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: prediction = last_val (short-lag persistence).
  4. If lag_days > 28 (long-lag branch):
     (a) Compute seasonal_date = target_end_date - 364 days.
         Find rows within ±21 days of seasonal_date; seasonal_median = their median.
         Fallback: expand to ±35 days, else use last_val.
     (b) Compute YoY intensity ratio:
         - Take last 4 rows of history.
         - For each, find the closest row to (that_date - 364 days) within ±14 days.
         - ratio = mean(current 4 values) / mean(matched last-year values).
         - Cap ratio to [0.5, 2.0].
         - Fallback: if no matched last-year rows or mean_lastyear <= 0, ratio = 1.0.
     (c) prediction = capped_ratio * seasonal_median.
  5. Ensure finite and nonnegative; else 0.

Rationale:
  The current season's spring level relative to last year's spring captures a year-to-year
  intensity multiplier. Scaling the robust seasonal median by this ratio adjusts for seasons
  that are stronger or weaker than last year. For example, if this year's flu is ~2x last
  year's in spring (266 vs 137), the November forecast should reflect that, reducing
  systematic under- or over-prediction on long-lag origins.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - lag_days = 203 > 28 → long-lag branch
  - seasonal_date = 2023-11-18; closest row is 2023-11-18 (652)
  - Last 4 rows: 2024-04-06(314), 2024-04-13(328), 2024-04-20(243), 2024-04-27(266)
  - mean_current = 287.75
  - Matched last-year includes 2023-04-29(137) for the 2024-04-27 row
  - ratio > 1 (capped at 2.0)
  - prediction = capped_ratio * 652 > 652 ✓
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: persistence
        prediction = last_val
    else:
        # Long-lag branch: seasonal median with YoY intensity ratio

        # (a) Seasonal median
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        if mask_21.any():
            seasonal_median = float(df.loc[mask_21, "admissions"].median())
        else:
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            if mask_35.any():
                seasonal_median = float(df.loc[mask_35, "admissions"].median())
            else:
                seasonal_median = last_val

        # (b) YoY intensity ratio from last 4 rows
        last_4 = df.tail(4)
        current_vals = []
        lastyear_vals = []

        for _, row in last_4.iterrows():
            current_vals.append(float(row["admissions"]))
            target_ly_date = row["date"] - pd.Timedelta(days=364)
            diffs = (df["date"] - target_ly_date).abs()
            min_idx = diffs.idxmin()
            min_gap = diffs.min()
            if min_gap <= pd.Timedelta(days=14):
                lastyear_vals.append(float(df.loc[min_idx, "admissions"]))

        if lastyear_vals and np.mean(lastyear_vals) > 0:
            mean_current = np.mean(current_vals)
            mean_lastyear = np.mean(lastyear_vals)
            ratio = mean_current / mean_lastyear
            ratio = float(np.clip(ratio, 0.5, 2.0))
        else:
            ratio = 1.0

        # (c) Final prediction
        prediction = ratio * seasonal_median

    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
