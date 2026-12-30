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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 685.6, "summary": "When target_end is within 28 days of the latest observation, admissions are near the current local level; mean of last 3 weeks tracks recent surge or decline. | Recent 3-week level (persistence) for weekly Texas influenza hospital admissions.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the mean of the last 3 "}, {"node_id": "n005", "status": "PASS", "mae": 704.4987012987012, "summary": "Scaling the prior-year target-period value by the ratio of the current last observation to the prior-year same-period value accounts for inter-seasonal intensity differences. When the current season | Seasonal ratio scaling for long-lag forecasting of weekly Texas influenza hospital admissions.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the mean o"}, {"node_id": "n013", "status": "PASS", "mae": 685.6, "summary": "The ratio scaling (prior_year_target * last_obs / prior_year_same) amplifies noise because flu seasons are largely independent; a strong or weak spring does not reliably predict the next fall's inte | Seasonal naive for long-lag forecasting of weekly Texas influenza hospital admissions.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the mean of the la"}, {"node_id": "n029", "status": "PASS", "mae": 533.0482142857143, "summary": "For target_lag_days > 28, the prior-year same-week value is the primary seasonal signal. A bounded current-spring/prior-spring ratio, shrunk 25% toward 1, uses additional released intensity informat | Long-lag seasonal anchor with shrunk spring ratio for weekly Texas influenza\nhospital admissions forecasting.\n\nMechanism:\n- Read ./input/task.json and ./input/history.csv.\n- Parse dates, sort by dat"}]
```

# Selected parent result

```json
{"mae": 533.0482142857143, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Long-lag seasonal anchor with shrunk spring ratio for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, keep rows with date <= min(issue_date, target_end_date).
- If no rows remain, write 0.
- Let last_date be the maximum remaining date and target_lag_days = target_end_date - last_date.
- If target_lag_days <= 28: prediction = admissions of the last row.
- If target_lag_days > 28 (long-lag branch):
  1. A = nearest admissions row to (target_end_date - 365 days) within 7 days
     (tie: earlier date); if none, use nearest within 35 days.
  2. C = admissions at last_date.
  3. S = nearest admissions row to (last_date - 365 days) within 7 days
     (tie: earlier date).
  4. If A is missing: prediction = median of last min(12, len) rows, or median of all.
  5. If A is found:
     - factor = 1.0
     - If S is found and S > 0: r = C / S, clip r to [0.8, 1.25],
       factor = 1 + 0.25 * (r - 1)
     - prediction = A * factor
- Clip to >= 0 and write finite JSON.

Rationale: The parent (seasonal naive) uses the prior-year same-week value directly.
This direction adds a bounded current-spring/prior-spring ratio, shrunk 25% toward 1,
to incorporate additional released intensity information without the full-ratio noise
seen in n005 (MAE 704.5 vs parent 685.6). The shrinkage keeps adjustments modest.

Check trace (sample n029):
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 > 28 → long branch.
  anchor = 2023-11-17; nearest within 7d is 2023-11-18 (A=373).
  C = 150 (at 2024-04-27).
  S anchor = 2023-04-27; nearest within 7d is 2023-04-29 (S=110).
  r = 150/110 = 1.3636 → clipped to 1.25.
  factor = 1 + 0.25*(1.25-1) = 1.0625.
  prediction = 373 * 1.0625 = 396.3125. ✓
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    if len(df) == 0:
        return None
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return float(candidate["admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date)
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: use the last row's admissions
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: seasonal anchor with shrunk spring ratio
            # Step 1: Find A (prior-year target anchor)
            anchor_target = target_end_date - timedelta(days=365)
            A = find_nearest_value(df, anchor_target, max_days=7)
            if A is None:
                # Widen search to 35 days
                A = find_nearest_value(df, anchor_target, max_days=35)

            if A is None:
                # Fallback: median of last min(12, len) rows, or median of all
                n = min(12, len(df))
                if n >= 3:
                    prediction = float(df["admissions"].iloc[-n:].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                # Step 2: C = admissions at last_date
                C = float(df["admissions"].iloc[-1])

                # Step 3: Find S (prior-year same-week as last_date)
                anchor_s = last_date - timedelta(days=365)
                S = find_nearest_value(df, anchor_s, max_days=7)

                # Step 4: Compute factor
                factor = 1.0
                if S is not None and S > 0:
                    r = C / S
                    r = max(0.8, min(1.25, r))
                    factor = 1.0 + 0.25 * (r - 1.0)

                # Step 5: prediction = A * factor
                prediction = A * factor

    # Clip to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
