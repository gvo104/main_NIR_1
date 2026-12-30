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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 685.6, "summary": "When target_end is within 28 days of the latest observation, admissions are near the current local level; mean of last 3 weeks tracks recent surge or decline. | Recent 3-week level (persistence) for weekly Texas influenza hospital admissions.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the mean of the last 3 "}, {"node_id": "n004", "status": "PASS", "mae": 529.8, "summary": "Using the most recent observed value instead of the 3-week mean captures the current level more accurately, especially during trends (surges or declines). Expected to reduce MAE on the 28 short-lag  | Last-value persistence for short lag, prior-year seasonal for long lag.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the most recent observed admissio"}, {"node_id": "n010", "status": "PASS", "mae": 339.1847403474301, "summary": "When the target is within 28 days of the last observation and prior-year values exist near both the last-observation date and the target date, scaling the prior-year target value by the ratio of cur | Seasonal ratio scaling for short lag, prior-year seasonal for long lag.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation:\n  (1) Compute anchor_last = last_date - 365 "}, {"node_id": "n022", "status": "PASS", "mae": 403.5281035287335, "summary": "Using the mean of the last 3 weeks divided by the mean of the prior-year corresponding 3 weeks as the scaling ratio reduces noise from single-week variability (e.g., the anomalously low 2 on 2024-10 | Multi-week seasonal ratio for short lag, prior-year seasonal for long lag.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation (short-lag branch):\n  (1) W = min(3, len(d"}]
```

# Selected parent result

```json
{"mae": 403.5281035287335, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Multi-week seasonal ratio for short lag, prior-year seasonal for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short-lag branch):
  (1) W = min(3, len(df)). Compute recent_mean = mean of last W admissions.
  (2) For each of the last W dates d_i, compute anchor_i = d_i - 365 days.
      Find the nearest row within 7 days; collect values into py_recent_vals.
  (3) If all W prior-year values are found and all > 0:
      py_recent_mean = mean(py_recent_vals).
  (4) Compute anchor_target = target_end_date - 365. Find nearest row within 7 days -> py_target.
  (5) If py_target is not None and py_recent_mean > 0:
      prediction = py_target * (recent_mean / py_recent_mean).
  (6) Fallback: if any prerequisite fails (missing prior-year values, zero denominator),
      prediction = last_value (persistence).

- If the gap exceeds 28 days (long-lag branch):
  Nearest prior-year within 7 days of target-365, else median of last 12,
  else median of all.

- Output is clipped to be nonnegative.

Applicability: The 3-week mean ratio is more robust than single-week ratio,
reducing sensitivity to individual noisy observations (e.g., anomalously low
values during early-season weeks with high week-to-week variance). This
should lower MAE on the 28 short-lag origins by producing a more stable
ratio estimate.

Deviation from parent: Replaced single-week seasonal ratio in the short-lag
branch with a 3-week mean seasonal ratio, per planner direction n010-d000.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the admissions value from the row closest to anchor_date within max_days.
    Ties broken by earlier date. Returns None if no row within max_days."""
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
        last_value = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Multi-week seasonal ratio for short lag
            W = min(3, len(df))
            recent_values = df["admissions"].iloc[-W:]
            recent_mean = recent_values.mean()

            # Find prior-year values for each of the last W dates
            py_recent_vals = []
            for i in range(W):
                d_i = df["date"].iloc[-(W - i)]
                anchor_i = d_i - timedelta(days=365)
                val = find_nearest_value(df, anchor_i, max_days=7)
                if val is not None:
                    py_recent_vals.append(val)

            # Find prior-year value for target
            anchor_target = target_end_date - timedelta(days=365)
            py_target = find_nearest_value(df, anchor_target, max_days=7)

            if (
                len(py_recent_vals) == W
                and all(v > 0 for v in py_recent_vals)
                and py_target is not None
            ):
                py_recent_mean = sum(py_recent_vals) / len(py_recent_vals)
                if py_recent_mean > 0:
                    prediction = py_target * (recent_mean / py_recent_mean)
                else:
                    prediction = last_value
            else:
                # Fallback: persistence
                prediction = last_value
        else:
            # Long-lag logic
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=7):
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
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
