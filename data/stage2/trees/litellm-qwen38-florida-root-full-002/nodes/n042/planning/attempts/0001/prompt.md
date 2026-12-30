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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 738.0714285714286, "summary": "Averaging the target week-of-month across all available years reduces year-to-year noise and gives a more robust seasonal estimate than a single-year analogue. Plausible in both lag regimes when 2+  | Seasonal Climatology (multi-year same-week average) for weekly Florida influenza\nhospital admissions.\n\nMechanism: Determine target month M and week-of-month W from target_end_date\n(W = ceil(day_of_m"}, {"node_id": "n009", "status": "PASS", "mae": 416.54285714285714, "summary": "For origins where the last observation is more than 28 days before target, the single most informative signal is the admission count on the same calendar position last year (exactly 364 days = 52 we | 364-day annual analogue for long-gap origins, with persistence for short-gap origins.\n\nMechanism:\n1. Read task.json to get target_end_date. Read history.csv.\n2. Compute gap = (target_end_date - last"}, {"node_id": "n020", "status": "PASS", "mae": 360.2201681272705, "summary": "The week-over-week seasonal progression from last year (ratio of last-year target-week to last-year same-position-as-last-obs) applied to the current last observation captures both the current year' | Seasonal ratio for short-gap origins with damped analogue for long-gap origins.\n\nMechanism:\n1. Read task.json for target_end_date; read history.csv.\n2. Compute gap = (target_end_date - last_obs_date"}, {"node_id": "n042", "status": "PASS", "mae": 368.6887395558419, "summary": "When the gap between last observation and target exceeds ~100 days, the last observation is from a different season (e.g., April spring values vs November peak) and is a poor level predictor. Increa | Gap-adaptive weight on annual analogue for long-gap origins.\n\nMechanism:\n1. Read task.json for target_end_date; read history.csv and sort by date.\n2. Compute gap = (target_end_date - last_obs_date)."}]
```

# Selected parent result

```json
{"mae": 368.6887395558419, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Gap-adaptive weight on annual analogue for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv and sort by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch): use seasonal ratio (last_obs * A / B),
   where A is the value closest to target_end_date - 364d and B is the value
   closest to last_obs_date - 364d. Fallback to persistence if A or B missing
   or B == 0.
4. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days. Find A via
      find_closest_value (±7 days).
   b) Compute weight w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0).
   c) If A found: prediction = w * A + (1 - w) * last_obs_value.
   d) Fallback if A not found: persistence (last_obs_value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.

Rationale: When the gap between last observation and target exceeds ~100 days,
the last observation is from a different season (e.g., April spring values vs
November peak) and is a poor level predictor. Increasing the weight on the
364-day analogue (same season as target) from 0.5 toward 0.9 as gap grows
anchors the forecast to the seasonally-relevant level.

Control check: gap=203, w=min(0.9, 0.5+0.4*175/100)=0.9,
prediction=0.9*652+0.1*266=613.4.
"""

import json
import math
import os
import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value from the row closest to target_date within max_days."""
    date_diff = (df["date"] - target_date).abs()
    min_diff_idx = date_diff.idxmin()
    min_diff = date_diff.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].loc[min_diff_idx])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # If history is empty, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Short-gap branch: seasonal ratio
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        lastobs_analogue_date = last_obs_date - pd.Timedelta(days=364)

        A = find_closest_value(df, target_analogue_date)
        B = find_closest_value(df, lastobs_analogue_date)

        if A is not None and B is not None and B > 0:
            prediction = last_obs_value * (A / B)
        else:
            # Fallback: persistence
            prediction = last_obs_value
    else:
        # Long-gap branch: gap-adaptive weight on annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A = find_closest_value(df, analogue_date)

        if A is not None:
            # Weight increases from 0.5 at gap=28 to 0.9 at gap>=128
            w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0)
            prediction = w * A + (1 - w) * last_obs_value
        else:
            # Fallback: persistence
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
