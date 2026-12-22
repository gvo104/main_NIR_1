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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 392.84272108843527, "summary": "When recent observations show a consistent directional trend (e.g., season onset), a linear fit to the last 6 weeks extrapolated to the target captures momentum better than a static level. Most usef | Linear trend on last 6 weeks, clamped at zero.\n\nMechanism: Fit OLS (y = a + b*x, x=0..k-1) to the last min(6, n) observations.\nExtrapolate to target_end_date via weeks_ahead = (target_end_date - las"}, {"node_id": "n008", "status": "PASS", "mae": 532.7142857142857, "summary": "Flu admissions repeat with similar timing year-over-year. Using the observation from the same calendar week last year (target_end_date minus 364 days) provides a stable seasonal anchor that avoids t | Seasonal naive: same week last year lookup.\n\nMechanism: Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).\nFind the row in history whose date is closest to target_last_year an"}, {"node_id": "n019", "status": "PASS", "mae": 334.0398536576485, "summary": "The pure same-week-last-year lookup discards the current season's level. For fresh origins, the ratio of the latest week to its own same-week-last-year equivalent estimates how much stronger or weak | YoY ratio-adjusted seasonal anchor for weekly NY influenza hospital admissions.\n\nMechanism:\n1. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0.\n2. Find the closest history r"}, {"node_id": "n040", "status": "PASS", "mae": 415.6438233793292, "summary": "Averaging the ratio over the last 4 weeks (and their prior-year counterparts) reduces variance in the ratio estimate. When the latest single week is noisy relative to its prior-year counterpart, the | Multi-week ratio-adjusted seasonal anchor for weekly NY influenza hospital admissions.\n\nMechanism:\n1. Read task.json and history.csv.\n2. Compute lag_days = (target_end_date - latest_date).days.\n3. I"}]
```

# Selected parent result

```json
{"mae": 415.6438233793292, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Multi-week ratio-adjusted seasonal anchor for weekly NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - latest_date).days.
3. If lag_days > 28 (stale): use parent logic (anchor or latest_val).
4. If lag_days <= 28 (fresh):
   a. Find anchor: closest row to target_end_date - 364 days within 28 days.
   b. Compute multi-week ratio: for each of the last min(4, n) weeks, find its
      closest prior-year counterpart (date - 364 days) within 28 days.
      Collect pairs (current_val, prior_val) where prior_val > 0.
   c. If at least 2 valid pairs: ratio = sum(current_vals) / sum(prior_vals),
      clipped to [0.25, 4.0].
   d. If exactly 1 valid pair: use that pair's ratio (single-week fallback).
      If 0 valid pairs: prediction = latest_val.
   e. prediction = (anchor_val or latest_val) * ratio.
5. Clamp to finite nonnegative.

Rationale: The parent computes ratio from a single week (latest_val / its prior-year
counterpart). A single-week ratio is sensitive to weekly noise. Averaging over the
last 4 weeks (and their prior-year counterparts) smooths the ratio estimate, giving
a more stable intensity adjustment and reducing MAE on fresh origins.
"""

import json
import os
import math

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Treat non-finite admissions as 0
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce").fillna(0)

        latest_date = df["date"].iloc[-1]
        latest_val = float(df["admissions"].iloc[-1])

        # lag_days: how far the latest observation is from target
        lag_days = (target_end_date - latest_date).days
        if lag_days < 0:
            lag_days = 0

        # Find anchor: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx_anchor = diffs.idxmin()
        min_diff_days = diffs.iloc[idx_anchor].days

        if min_diff_days <= 28:
            anchor_val = float(df["admissions"].iloc[idx_anchor])
        else:
            anchor_val = None

        if lag_days > 28:
            # Stale: use unadjusted anchor
            if anchor_val is not None:
                prediction = anchor_val
            else:
                prediction = latest_val
        else:
            # Fresh: multi-week ratio adjustment
            num_weeks = min(4, n)
            current_vals = []
            prior_vals = []

            for i in range(n - num_weeks, n):
                curr_date = df["date"].iloc[i]
                curr_val = float(df["admissions"].iloc[i])

                # Find closest prior-year counterpart
                prior_date_target = curr_date - pd.Timedelta(days=364)
                diffs2 = (df["date"] - prior_date_target).abs()
                idx_prior = diffs2.idxmin()
                min_diff2_days = diffs2.iloc[idx_prior].days

                if min_diff2_days <= 28:
                    prior_val = float(df["admissions"].iloc[idx_prior])
                    if prior_val > 0:
                        current_vals.append(curr_val)
                        prior_vals.append(prior_val)

            if len(current_vals) >= 2:
                # Multi-week ratio
                ratio = sum(current_vals) / sum(prior_vals)
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            elif len(current_vals) == 1:
                # Single-week ratio fallback
                ratio = current_vals[0] / prior_vals[0]
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            else:
                # No valid pairs
                prediction = latest_val

    # Clamp to finite nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
