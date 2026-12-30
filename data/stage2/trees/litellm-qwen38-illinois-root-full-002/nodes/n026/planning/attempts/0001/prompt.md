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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 450.6, "summary": "The value at the same calendar position one year prior is the best predictor when no recent data exists (long lag) and a reasonable baseline for short lag. Expected effect: captures seasonal timing  | Annual Analogue (Seasonal Naive) forecast for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Compute target_end_date minus 365 days.\n  - Find the observation in history closest to th"}, {"node_id": "n005", "status": "PASS", "mae": 404.95599999999996, "summary": "Instead of a hard switch, smoothly blend the recent level (mean of last 4 observations) with the seasonal analogue using a weight that decays linearly from 1.0 at lag=14 to 0.0 at lag=164. This capt | Lag-decay blend: weighted interpolation between recent level and seasonal analogue.\n\nMechanism:\n  - Compute target_lag_days from last observation date to target_end_date.\n  - Compute recent_level = "}, {"node_id": "n012", "status": "PASS", "mae": 265.0857142857143, "summary": "For 14-day lags (28/35 origins), the most recent observation captures the current epidemic state better than a 4-week mean, especially during trend phases. Using the last value directly should match | Last-observation persistence with seasonal fallback.\n\nMechanism:\n  - Compute target_lag_days = (target_end_date - last_obs_date).days.\n  - If target_lag_days <= 14: prediction = last observed admiss"}, {"node_id": "n026", "status": "PASS", "mae": 283.61159249969654, "summary": "For short-lag origins, projecting the last observation along last year's seasonal trajectory (ratio of last-year target to last-year same-position) captures the epidemic's expected growth or decline | Seasonally-scaled persistence (ratio method) for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Compute target_lag_days = (target_end_date - last_obs_date).days.\n  - If target_lag_da"}]
```

# Selected parent result

```json
{"mae": 283.61159249969654, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonally-scaled persistence (ratio method) for weekly Illinois influenza hospital admissions.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14 (short-lag, ~28/35 origins):
    (1) Compute target_minus_1yr = target_end_date - 365 days.
    (2) Find the observation in history closest to (last_obs_date - 365 days) within ±10 days;
        call its value ly_same.
    (3) Find the observation closest to target_minus_1yr within ±10 days; call its value ly_target.
    (4) If ly_same > 0 and ly_target is found and n_rows >= 53:
         prediction = last_obs * (ly_target / ly_same)
    (5) Fallback: if ly_same is 0, not found, or n_rows < 53, use pure persistence (last_obs).
  - If target_lag_days > 14 (long-lag, ~7/35 origins):
    Seasonal analogue logic from parent:
    - If n_rows < 53: median of observations in same calendar month ±1.
    - Otherwise: find observation closest to (target_end_date - 365 days) within ±14 days;
      if found use its value, else mean of 3 nearest.
  - Clip to [0, inf]. Fallback to 0.0 if history is empty.

Applicability:
  - The ratio method captures the epidemic's expected growth or decline shape by projecting
    the last observation along last year's seasonal trajectory. When the epidemic is in a
    trend phase (growth or decline), the ratio of last-year target to last-year same-position
    encodes the expected directional change, reducing MAE compared to flat persistence.

Deviation from parent:
  - Replaces pure persistence (last_obs) in the short-lag branch with the seasonally-scaled
    ratio method, which projects the last observation along last year's seasonal shape.
  - The long-lag branch is unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 14:
            # Seasonally-scaled persistence (ratio method)
            target_minus_1yr = target_end_date - pd.Timedelta(days=365)
            last_obs_minus_1yr = last_obs_date - pd.Timedelta(days=365)

            # Find observation closest to (last_obs_date - 365 days) within ±10 days
            date_diffs_same = (df["date"] - last_obs_minus_1yr).abs()
            closest_same_idx = date_diffs_same.idxmin()
            closest_same_diff = date_diffs_same[closest_same_idx]

            ly_same = None
            if closest_same_diff <= pd.Timedelta(days=10):
                ly_same = float(df.loc[closest_same_idx, "admissions"])

            # Find observation closest to target_minus_1yr within ±10 days
            date_diffs_target = (df["date"] - target_minus_1yr).abs()
            closest_target_idx = date_diffs_target.idxmin()
            closest_target_diff = date_diffs_target[closest_target_idx]

            ly_target = None
            if closest_target_diff <= pd.Timedelta(days=10):
                ly_target = float(df.loc[closest_target_idx, "admissions"])

            # Apply ratio method or fallback to persistence
            if (
                ly_same is not None
                and ly_same > 0
                and ly_target is not None
                and n_rows >= 53
            ):
                prediction = last_obs * (ly_target / ly_same)
            else:
                prediction = last_obs
        else:
            # Long-lag: seasonal analogue (unchanged from parent)
            if n_rows < 53:
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
