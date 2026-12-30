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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 437.5027941426551, "summary": "Primary signal: ratio of current season's recent level to last year's same period, applied to last year's target value. Expected effect: adjusts the annual analogue for year-to-year intensity differ | Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions\n     (last_year_same"}, {"node_id": "n009", "status": "PASS", "mae": 742.4886352047546, "summary": "The parent's single-week ratio is noisy. Using the median of 4-8 week-over-year ratios reduces variance. Using a window average (±3 weeks) for the seasonal target instead of a single point further r | Robust multi-week median ratio with seasonal window average for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute seasonal window: find all rows within ±21 days of (target_end_d"}, {"node_id": "n020", "status": "PASS", "mae": 416.54285714285714, "summary": "For the 28 released origins with a 14-day lag from the latest released observation to target_end_date, the latest weekly admissions is the most direct available predictor; using it for short lags an | Short-lag persistence with seasonal fallback for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json. Parse dates, sort by date.\n  2. Compute lag_days = (ta"}, {"node_id": "n042", "status": "PASS", "mae": 416.54285714285714, "summary": "A single seasonal point is noisy; taking the median of all history rows within ±21 days of (target_end_date - 364d) reduces variance in the long-lag forecast. Expected benefit: lower MAE on the 7 lo | Robust seasonal median for long-lag forecasting of weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json. Parse dates, sort by date.\n  2. Compute lag_days = ("}]
```

# Selected parent result

```json
{"mae": 416.54285714285714, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Robust seasonal median for long-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: the most recent observation is the best short-horizon predictor.
     Set prediction = last_val.
  4. If lag_days > 28: compute seasonal_date = target_end_date - 364 days.
     Find all history rows where |row.date - seasonal_date| <= 21 days.
     If at least one row exists in that window, prediction = median of those rows' admissions.
     Otherwise expand the window to ±35 days. If still no rows, fall back to last_val.
  5. Ensure the prediction is finite and nonnegative; otherwise set to 0.

Rationale:
  The parent (n020) uses a single-point seasonal fallback (closest row to target_end_date - 364d).
  A single seasonal point is noisy; taking the median of all history rows within ±21 days of
  the seasonal date reduces variance in the long-lag forecast. This is expected to lower MAE
  on the 7 long-lag origins where the parent's single-point seasonal fallback adds ~44 extra
  error per origin versus pure persistence.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - lag_days = (2024-11-16 - 2024-04-27).days = 203
  - 203 > 28 → long-lag branch
  - seasonal_date = 2024-11-16 - 364 days = 2023-11-18
  - Rows within ±21 days of 2023-11-18: includes 2023-11-18 (652) and potentially others
  - prediction = median of those values (>= 1 value in window)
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

    # If no rows, write 0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    # Compute lag in days
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: persistence
        prediction = last_val
    else:
        # Long-lag branch: robust seasonal median
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        # Try ±21 days first
        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        window_21 = df.loc[mask_21, "admissions"]

        if len(window_21) >= 1:
            prediction = float(np.median(window_21.values))
        else:
            # Expand to ±35 days
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            window_35 = df.loc[mask_35, "admissions"]

            if len(window_35) >= 1:
                prediction = float(np.median(window_35.values))
            else:
                # No seasonal rows found; fall back to last value
                prediction = last_val

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
