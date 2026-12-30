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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 685.6, "summary": "When target_end is within 28 days of the latest observation, admissions are near the current local level; mean of last 3 weeks tracks recent surge or decline. | Recent 3-week level (persistence) for weekly Texas influenza hospital admissions.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the mean of the last 3 "}, {"node_id": "n005", "status": "PASS", "mae": 704.4987012987012, "summary": "Scaling the prior-year target-period value by the ratio of the current last observation to the prior-year same-period value accounts for inter-seasonal intensity differences. When the current season | Seasonal ratio scaling for long-lag forecasting of weekly Texas influenza hospital admissions.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the mean o"}, {"node_id": "n012", "status": "PASS", "mae": 593.8167965367966, "summary": "When admissions are in a strong surge or decline (as in the short_lag case where values rise from 2 to 182 over 6 weeks), a flat mean of the last 3 weeks underpredicts the next week. A linear trend  | Linear trend extrapolation for short-lag forecasting of weekly Texas influenza hospital admissions.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation (short lag):\n  1."}]
```

# Selected parent result

```json
{"mae": 593.8167965367966, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Linear trend extrapolation for short-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. Take the last min(6, len(df)) rows.
  2. If len >= 3, assign x = 0, 1, ..., n-1 and fit a linear OLS (numpy polyfit degree 1).
  3. Predict at x = n (one step beyond the last observation).
  4. Clip to nonnegative.
  5. Fallback: if fewer than 3 rows, use the last observation directly.

- If the gap exceeds 28 days (long lag):
  1. Find prior-year target value: nearest row to target_end_date - 365 within 7 days.
  2. Find prior-year same-period value: nearest row to last_obs_date - 365 within 7 days.
  3. If both exist and prior_year_same_period > 0:
     prediction = prior_year_target * (last_obs / prior_year_same_period)
  4. Fallback if prior_year_same_period is 0 or not found: use prior_year_target directly.
  5. If prior_year_target not found either: median of last 12 rows, else median of all.

Applicability: The linear trend captures momentum during surges or declines in the
short-lag case, where a flat mean of recent values would underpredict (or overpredict)
the next week. The long-lag branch uses seasonal ratio scaling to handle the large
calendar gaps common in influenza data where the last observation may lag the target
by up to 203 days.

Deviation from planner: None. The implementation follows the instructions exactly.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: linear trend extrapolation
            n = min(6, len(df))
            recent = df["admissions"].iloc[-n:].values.astype(float)

            if n >= 3:
                x = np.arange(n, dtype=float)
                # Fit linear OLS: y = slope * x + intercept
                coeffs = np.polyfit(x, recent, deg=1)
                slope, intercept = coeffs[0], coeffs[1]
                # Predict one step beyond the last observation
                prediction = slope * n + intercept
            else:
                # Fallback: fewer than 3 rows, use last observation
                prediction = last_obs
        else:
            # Long lag branch: seasonal ratio scaling
            # Step 1: Find prior-year target value
            anchor_target = target_end_date - timedelta(days=365)
            prior_year_target = find_nearest_value(df, anchor_target, max_days=7)

            if prior_year_target is not None:
                # Step 2: Find prior-year same-period value
                anchor_same = last_date - timedelta(days=365)
                prior_year_same = find_nearest_value(df, anchor_same, max_days=7)

                if prior_year_same is not None and prior_year_same > 0:
                    # Step 3: Scale by seasonal ratio
                    prediction = prior_year_target * (last_obs / prior_year_same)
                else:
                    # Step 4: Fallback - use prior_year_target directly
                    prediction = prior_year_target
            else:
                # Step 5: prior_year_target not found - median of last 12
                n = min(12, len(df))
                prediction = df["admissions"].iloc[-n:].median()

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
