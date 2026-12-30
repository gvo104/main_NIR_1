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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 667.2857142857143, "summary": "Primary signal: admissions at the same calendar period one year prior. Expected effect: captures the seasonal peak/trough pattern. Plausible in both lag regimes, especially long_lag where recent dat | Annual Analogue forecast for weekly Florida influenza hospital admissions.\n\nMechanism: The primary signal is the admissions value at the same calendar\nperiod one year prior (target_end_date - 364 da"}, {"node_id": "n005", "status": "PASS", "mae": 529.0077587981308, "summary": "The raw annual analogue assumes this year's flu intensity at a given calendar position equals last year's. Scaling the analogue by a damped ratio of this year's recent level to last year's same-peri | Damped ratio-scaled annual analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute the annual analogue: find the admissions value at the calendar position\n   one year befor"}, {"node_id": "n012", "status": "PASS", "mae": 353.51428571428573, "summary": "The persistence baseline (MAE 407.74) outperforms the ratio-scaled annual analogue (MAE 529.01) by 121 points, indicating recent level is a dominant signal especially in short-lag. Blending persiste | Lag-adaptive persistence-analogue blend for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute the lag: lag_days = (target_end_date - last_obs_date).days\n2. Compute persistence: th"}, {"node_id": "n026", "status": "PASS", "mae": 354.91828571428573, "summary": "Averaging 2-3 weeks around the analogue date reduces single-week noise in the seasonal reference, producing a more stable analogue estimate. Expected to reduce variance in predictions especially whe | Multi-week seasonal window analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute the lag: lag_days = (target_end_date - last_obs_date).days\n2. Compute persistence: the la"}]
```

# Selected parent result

```json
{"mae": 354.91828571428573, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Multi-week seasonal window analogue for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the lag: lag_days = (target_end_date - last_obs_date).days
2. Compute persistence: the last observed admissions value.
3. Compute the annual analogue date: target_end_date - 364 days (preserving day-of-week).
4. Find all rows in history with |date - analogue_date| <= 14 days.
   - If 2 or more rows found: analogue_value = mean of their admissions.
   - If exactly 1 row found: analogue_value = that row's admissions.
   - If 0 rows within 14 days but some within 21 days: use the closest row (parent behavior).
   - If 0 rows within 21 days: fallback to persistence.
5. Blend based on lag:
   - Short lag (<= 28 days): 0.7 * persistence + 0.3 * analogue
   - Long lag (> 28 days): 0.3 * persistence + 0.7 * analogue
6. Clip to 0.0, check finiteness.

Rationale: Averaging 2-3 weeks around the analogue date reduces single-week noise
in the seasonal reference, producing a more stable analogue estimate. This is
most impactful for short-lag origins where the analogue contributes 30% of the
prediction and the closest single point may be an outlier relative to neighbors.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Fallback: insufficient history
    if n_rows < 2:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 1: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 2: Persistence
    persistence = float(df["admissions"].iloc[-1])

    # Step 3: Annual analogue date (364 days = 52 weeks, preserves day-of-week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Step 4: Find all rows within 14 days of analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    within_14 = date_diffs <= pd.Timedelta(days=14)
    window_14_indices = df.index[within_14].tolist()

    if len(window_14_indices) >= 1:
        # Use mean of all rows within the 14-day window
        analogue_value = float(df.loc[window_14_indices, "admissions"].mean())
    else:
        # No rows within 14 days; check within 21 days (parent fallback)
        within_21 = date_diffs <= pd.Timedelta(days=21)
        window_21_indices = df.index[within_21].tolist()

        if len(window_21_indices) == 0:
            # No row close enough, use persistence
            prediction = persistence
            prediction = max(0.0, prediction)
            if not np.isfinite(prediction):
                prediction = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return
        else:
            # Use the closest row within 21 days (same as parent)
            min_diff_idx = int(date_diffs.idxmin())
            analogue_value = float(df.loc[min_diff_idx, "admissions"])

    # Step 5: Blend based on lag
    if lag_days <= 28:
        prediction = 0.7 * persistence + 0.3 * analogue_value
    else:
        prediction = 0.3 * persistence + 0.7 * analogue_value

    # Step 6: Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, persistence)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
