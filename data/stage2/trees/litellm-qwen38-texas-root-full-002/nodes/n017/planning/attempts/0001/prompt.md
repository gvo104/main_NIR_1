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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 538.3956462585035, "summary": "In short_lag, admissions may have momentum; a least-squares trend over the last 6 weeks extrapolated to target_end captures acceleration or decay. | Recent 6-week linear trend forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Fit a least-squares linear trend (y = a + b*t) to the last 6 weekly\nobservations, then extrapolate to "}, {"node_id": "n007", "status": "PASS", "mae": 557.2943475572047, "summary": "For long-lag origins (target 161-203 days ahead), the prior-year target-period value alone ignores inter-annual level shifts. Adjusting it by the ratio of the most recent observation to its own prio | Ratio-adjusted seasonal forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Short-lag (target within 28 days of last observation): Fit a least-squares\n  linear trend to the last 6"}, {"node_id": "n017", "status": "PASS", "mae": 539.2493506493506, "summary": "The persistence ancestor had the lowest MAE in the supplied path, so 6-week trend extrapolation may add short-lag error; use the latest observation for lag<=28. For long-lag origins, retain the seas | Persistence short-lag and bounded long-lag seasonal blend for weekly Texas\ninfluenza hospital admissions.\n\nMechanism:\n- Short-lag (target within 28 days of last observation): Use the last\n  observat"}]
```

# Selected parent result

```json
{"mae": 539.2493506493506, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Persistence short-lag and bounded long-lag seasonal blend for weekly Texas
influenza hospital admissions.

Mechanism:
- Short-lag (target within 28 days of last observation): Use the last
  observation value directly (persistence). This avoids the added noise from
  trend extrapolation on very short horizons.
- Long-lag (target more than 28 days beyond last observation): Blend 50%
  prior-year target value with 50% ratio-adjusted prior-year target value.
  The ratio captures inter-annual level shifts by comparing the latest
  observation to its own prior-year equivalent. Blending with the raw prior
  target reduces single-week ratio variance.

Fallbacks:
- If prior_anchor_val is 0 or not found: use prior_target_val directly.
- If prior_target_val not found within 14 days: use median of last min(12, n)
  observations.
- If no observations at all: prediction = 0.

Deviation from parent:
- Replaced 6-week linear trend extrapolation with simple persistence for
  short-lag origins (trend added noise on 1-4 week horizons).
- Replaced pure ratio adjustment with 50/50 blend for long-lag origins to
  reduce variance from a single ratio estimate.
- Used 52 weeks (364 days) instead of 365 days for prior-year alignment to
  maintain weekly calendar consistency.

Control check (n017):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_target = 2024-11-16 - 52w = 2023-11-18 → closest obs = 373
- prior_anchor = 2024-04-27 - 52w = 2023-04-29 → closest obs = 110
- ratio = 150/110 ≈ 1.3636; ratio_pred = 373 * 1.3636 ≈ 508.6
- prediction = 0.5*373 + 0.5*508.6 ≈ 440.8
"""

import json
import os

import numpy as np
import pandas as pd


def closest(df, d):
    """Find the nearest observation to date d within 14 calendar days.
    Tie-break: choose the earliest date. Returns admissions as float or None."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - d).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=14):
        return None
    candidates = df[diffs == min_diff]
    earliest_date = candidates["date"].min()
    return float(df.loc[df["date"] == earliest_date, "admissions"].iloc[0])


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    # Cutoff: only use observations published by issue_date (and before target)
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= cutoff
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        lag_days = (target - last_date).days

        if lag_days <= 28:
            # Short-lag: persistence
            prediction = last_val
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
        else:
            # Long-lag: bounded seasonal blend
            prior_target_date = target - pd.Timedelta(weeks=52)
            prior_anchor_date = last_date - pd.Timedelta(weeks=52)

            prior_target_val = closest(df, prior_target_date)
            prior_anchor_val = closest(df, prior_anchor_date)

            if prior_target_val is not None:
                if prior_anchor_val is not None and prior_anchor_val > 0:
                    ratio = last_val / prior_anchor_val
                    ratio_pred = prior_target_val * ratio
                    prediction = 0.5 * prior_target_val + 0.5 * ratio_pred
                else:
                    prediction = prior_target_val
            else:
                k = min(12, n)
                prediction = float(df["admissions"].iloc[-k:].median())

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
