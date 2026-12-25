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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 567.4522448979591, "summary": "In the short-lag regime, the most recent 6 weekly observations follow a locally linear trend that can be extrapolated 1-2 weeks forward to the target date. | Recent Linear Trend Extrapolation for weekly California influenza hospital admissions.\n\nMechanism: Fit OLS to the last 6 observations (x = 0..5), extrapolate to\ntarget_end_date using the calendar-da"}, {"node_id": "n006", "status": "PASS", "mae": 779.6286413716025, "summary": "Adjusting the same-week-last-year forecast by the mean ratio of recent observations to their 364-day-prior counterparts captures inter-season intensity differences while preserving seasonal shape. E | Concurrent Season Ratio Adjustment for weekly California influenza hospital admissions.\n\nMechanism:\n1. Find the same-week-last-year observation (closest to target_end_date - 364 days)\n   as the seas"}, {"node_id": "n014", "status": "PASS", "mae": 481.568852718579, "summary": "Because the parent's aggregate MAE (779.63) is worse than the persistence ancestor (525.77), the six-pair ratio average may be overfitting seasonal scale. At the 28 one-week-ahead origins, the newes | Short-lag latest-pair 364-day ratio for weekly California influenza hospital admissions.\n\nMechanism:\n1. Determine the gap between the last observed date and target_end_date.\n2. If gap <= 21 days (sh"}, {"node_id": "n030", "status": "PASS", "mae": 471.82599557572183, "summary": "For the 7 long-lag origins (gap 161-203 days), the last observation is from a different season (e.g., April for a November target). Replacing persistence with the nearest 364-day-prior observation d | Long-lag 364-day seasonal base for weekly California influenza hospital admissions.\n\nMechanism:\n1. Determine the gap between the last observed date and target_end_date.\n2. If gap <= 21 days (short-l"}]
```

# Selected parent result

```json
{"mae": 471.82599557572183, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Long-lag 364-day seasonal base for weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap <= 21 days (short-lag branch): identical to parent — find seasonal base
   at target_end_date - 364, scan last 3 observations for a 364-day ratio, and
   predict seasonal_base * ratio (or seasonal_base if no valid ratio).
3. If gap > 21 days (long-lag branch, the key modification):
   a. Compute target_ly = target_end_date - 364 days.
   b. Find the nearest observation to target_ly in the full history; accept as
      seasonal base only if within 21 days and value > 0.
   c. If a valid seasonal base is found, use it directly as the prediction.
      (No ratio is applied because in the long-lag case the recent observations
      are from a different season, making a ratio based on them misleading.)
   d. Fallback: if no valid seasonal base, use the last finite observation.
4. Clip to [0, inf) and ensure finite.

Rationale: In long-lag origins (gap 161-203 days), the last observation is from
a different season (e.g., April end-of-season for a November target). The parent's
persistence strategy uses a stale value (e.g., 151 from April) when the true target
is in peak season (e.g., 360 from the same week last year). Using the 364-day-prior
observation directly captures the seasonal level and is expected to reduce MAE
on the 7 long-lag origins by an estimated 100-250 each.

Control check trace:
- target_end_date = 2024-11-16, last obs = 2024-04-27 (value 151), gap = 203 > 21.
- target_ly = 2024-11-16 - 364 = 2023-11-18. Nearest obs: 2023-11-18, value 360.
- Within 21 days (0 days), value > 0. Prediction = 360. Matches expected.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def find_nearest_obs(df, target_date, max_days=21):
    """Find the nearest observation to target_date. Returns (value, days_diff) or (None, None)."""
    diffs = (df["date"] - target_date).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days
    if min_diff_days <= max_days:
        val = float(df["admissions"].iloc[min_diff_idx])
        if val > 0:
            return val, min_diff_days
    return None, None


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)
    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap > 21:
        # --- Long-lag branch: 364-day seasonal base ---
        target_ly = target_end_date - pd.Timedelta(days=364)
        seasonal_base, _ = find_nearest_obs(df, target_ly, max_days=21)

        if seasonal_base is not None:
            pred = seasonal_base
        else:
            # Fallback: last finite observation
            pred = float(df["admissions"].iloc[-1])

        pred = max(0.0, float(pred))
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Short-lag branch (same as parent) ---
    target_ly = target_end_date - pd.Timedelta(days=364)
    seasonal_base, _ = find_nearest_obs(df, target_ly, max_days=21)

    if seasonal_base is None:
        # No valid base: use last finite value
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Scan last up to 3 finite rows from newest to oldest for a valid ratio ---
    ratio = None
    recent = df.tail(3)

    for i in range(len(recent) - 1, -1, -1):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])

        prior_target = d - pd.Timedelta(days=364)
        prior_val, prior_diff = find_nearest_obs(df, prior_target, max_days=21)

        if prior_val is not None:
            ratio = v / prior_val
            break

    # --- Compute prediction ---
    if ratio is not None:
        pred = seasonal_base * ratio
    else:
        pred = seasonal_base

    # --- Final safety: clip and ensure finite ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```
