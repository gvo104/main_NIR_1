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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 470.77142857142854, "summary": "Primary signal is annual seasonality. When target_end_date has a published value exactly 52 weeks earlier, that value estimates the target, especially in long_lag where current-season data are missi | 52-Week Calendar Analogue for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. Compute d0 = target_end_date - 364 days.\nIf a history row exists at ex"}, {"node_id": "n006", "status": "PASS", "mae": 335.8978118206787, "summary": "The ratio between the 52-week analogue and the value 2 weeks before it captures the expected seasonal slope. Multiplying the most recent observation by this ratio yields a forecast that reflects bot | Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal combines annual seasonality with current-season intensity.\n1. Compute d0 = target_end_date - 364"}, {"node_id": "n015", "status": "PASS", "mae": 436.2802632783868, "summary": "The parent uses a single (analogue, pre_analogue) pair and a single recent observation, making the forecast sensitive to anomalous values in any one week. Computing the seasonal ratio at multiple of | Multi-point seasonal ratio with smoothed recent level for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Compute d0 = target_end_date - 364 days (52-week analogue date).\n2. Compute multi"}, {"node_id": "n032", "status": "PASS", "mae": 378.13788311497393, "summary": "The parent's multi-point ratio averaging (k=1,3,5) and 4-observation smoothing dilute the strongest available signal. For the 28 origins with 14-day lag, the most recent observation is only 2 weeks  | Single-ratio seasonal forecast with most recent observation for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Compute d0 = target_end_date - 364 days (52-week analogue date).\n2. Find va"}]
```

# Selected parent result

```json
{"mae": 378.13788311497393, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Single-ratio seasonal forecast with most recent observation for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Find val_d0 = admissions at d0 (exact or nearest within 14 days).
   Find val_d0_28 = admissions at d0 - 28 days (exact or nearest within 14 days).
3. If both values are available and val_d0_28 > 0:
   ratio = val_d0 / val_d0_28
   prediction = most_recent_admissions * ratio
4. Fallback if ratio unavailable:
   - If val_d0 is not None: prediction = val_d0
   - Otherwise: prediction = mean of last 3 observations
5. Clamp to nonnegative finite.

Applicability: Best when the most recent observation is highly informative (e.g., 14-day lag origins
where the last observation is only 2 weeks before target). Using a single ratio at the 28-day
offset preserves the high-signal recent value without diluting it through multi-point averaging
or smoothing. The ancestor n006 achieved MAE 335.90 with this approach vs. the parent's 436.28.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        d0_28 = pd.Timestamp(d0 - timedelta(days=28))

        # Find values at d0 and d0 - 28
        val_d0 = find_value_at_date(df, d0, max_diff_days=14)
        val_d0_28 = find_value_at_date(df, d0_28, max_diff_days=14)

        # Most recent observation
        most_recent = float(df["admissions"].iloc[-1])

        # Primary mechanism: single ratio scaled by most recent observation
        if val_d0 is not None and val_d0_28 is not None and val_d0_28 > 0:
            ratio = val_d0 / val_d0_28
            prediction = most_recent * ratio
        else:
            # Fallback: use direct analogue
            if val_d0 is not None:
                prediction = val_d0
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
