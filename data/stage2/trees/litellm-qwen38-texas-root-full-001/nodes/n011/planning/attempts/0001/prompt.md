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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 672.8857142857142, "summary": "Primary signal is short-run level/persistence. When the latest observation is close to target_end_date, the mean of the last three published weekly values approximates the target week; strongest in  | Recent Three-Week Average for Texas influenza hospital admissions.\n\nMechanism: Forecast = max(0, mean of the last 3 published weekly admissions).\nWhen fewer than 3 rows are available, use the mean o"}, {"node_id": "n004", "status": "PASS", "mae": 514.2857142857143, "summary": "The most recent published observation is the best single predictor for weekly influenza admissions when the lag to target is short (14 days). The 3-week average dilutes the signal by mixing in older | Last-observation persistence for Texas influenza hospital admissions.\n\nMechanism: Forecast = max(0, admissions of the last published weekly observation\non or before issue_date). This is the simplest"}, {"node_id": "n011", "status": "PASS", "mae": 529.8, "summary": "The seven long-lag origins can share a stale spring latest observation while their target weeks move from early October to mid-November, so persistence can repeat the same prediction. A prior-year t | Lag-gated prior-year target anchor for Texas influenza hospital admissions.\n\nMechanism:\n- If the gap between the last published observation and the target week is <= 21 days,\n  use simple persistenc"}]
```

# Selected parent result

```json
{"mae": 529.8, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Lag-gated prior-year target anchor for Texas influenza hospital admissions.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days,
  use simple persistence (last observation value).
- If the gap is > 21 days, use a prior-year seasonal anchor: find the observation
  nearest to (target_end_date - 1 year) in the kept history, and use its value.
  Search radius expands from 7 to 14 to 21 days; ties broken by later date.
- Fallback chain: 1-year anchor → 2-year anchor → median of rows within 7 days
  of the 1-year anchor → last valid observation → 0.

Rationale:
During long-lag origins (161-203 days), the latest observation is from spring
(stale) while the target is in autumn/winter. The prior-year value at the same
calendar week captures the seasonal level much better than persistence.
For short-lag origins (<= 21 days), persistence remains appropriate as the
latest observation is recent and relevant.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, anchor_date, max_days):
    """Find the row in df nearest to anchor_date within max_days.
    Ties broken by later date. Returns (date, value) or (None, None)."""
    if len(df) == 0:
        return None, None

    diffs = (df["date"] - anchor_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]

    if len(candidates) == 0:
        return None, None

    min_diff = (candidates["date"] - anchor_date).abs().min()
    tied = candidates[(candidates["date"] - anchor_date).abs() == min_diff]

    # Tie: pick later date
    best = tied.sort_values("date", ascending=False).iloc[0]
    return best["date"], best["admissions"]


def _anchor_step(df, target_end_date):
    """Try 1-year anchor, then 2-year, then median near 1-year, then last valid obs, then 0."""
    # 1-year shift with expanding radius
    anchor_1yr = target_end_date - pd.DateOffset(years=1)
    d, v = find_nearest_row(df, anchor_1yr, 7)
    if d is None:
        d, v = find_nearest_row(df, anchor_1yr, 14)
    if d is None:
        d, v = find_nearest_row(df, anchor_1yr, 21)

    if d is not None and pd.notna(v):
        return max(0.0, float(v))

    # 2-year shift with expanding radius
    anchor_2yr = target_end_date - pd.DateOffset(years=2)
    d, v = find_nearest_row(df, anchor_2yr, 7)
    if d is None:
        d, v = find_nearest_row(df, anchor_2yr, 14)
    if d is None:
        d, v = find_nearest_row(df, anchor_2yr, 21)

    if d is not None and pd.notna(v):
        return max(0.0, float(v))

    # Median of kept rows within 7 days of the one-year target anchor
    diffs = (df["date"] - anchor_1yr).abs()
    mask = diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        vals = candidates["admissions"].dropna()
        if len(vals) > 0:
            return max(0.0, float(vals.median()))

    # Last valid observation
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            return max(0.0, float(val))

    return 0.0


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Find d0/v0: latest non-missing row
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        # No valid observation, go directly to anchor step
        prediction = _anchor_step(df, target_end_date)
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            prediction = max(0.0, v0)
        else:
            prediction = _anchor_step(df, target_end_date)

    # Ensure finite nonnegative
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```
