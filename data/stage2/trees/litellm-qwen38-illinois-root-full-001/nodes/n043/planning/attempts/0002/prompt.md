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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 275.22857142857146, "summary": "Level persistence: the most recent observation is the best single-point estimate of the current level. Primary signal is the last observed value itself. Most reliable in short_lag where the last obs | Naive Last Observation forecast for weekly Illinois influenza hospital admissions.\n\nMechanism: The forecast is the admissions value of the last row in history.csv,\nclamped to be nonnegative. This se"}, {"node_id": "n009", "status": "PASS", "mae": 466.03619077672414, "summary": "A learned gap-aware linear model can combine previous-year target, last available value, last previous-year value, and availability gap. It should lower MAE by using multi-year seasonal lag relation | Gap-aware seasonal Ridge model for weekly Illinois influenza hospital admissions.\n\nMechanism: A Ridge regression model is trained on simulated forecast origins across\nthe history. For each potential"}, {"node_id": "n020", "status": "PASS", "mae": 1187735.326969138, "summary": "The parent's pooled Ridge combines all 14-day and 161-203-day origins in one raw linear model, which is consistent with its worse aggregate MAE (466 vs 275). Stratifying by lag, standardising, model | Lag-stratified log1p seasonal Ridge with long-gap prior fallback.\n\nMechanism: Instead of pooling all lag values in one model (as the parent does),\nthis implementation stratifies training examples by"}, {"node_id": "n043", "status": "PASS", "mae": 286.00891034620025, "summary": "For 161-203 day origins, same-lag Ridge usually has too few rows and the parent fallback discards recent year-over-year level. A bounded previous-year target scaled by recent paired ratios should im | Bounded year-over-year ratio prior for long gaps.\n\nMechanism: For each forecast origin, compute the gap between the last available\nobservation and the target end date. Use a ratio of recent current-"}]
```

# Selected parent result

```json
{"mae": 286.00891034620025, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Bounded year-over-year ratio prior for long gaps.

Mechanism: For each forecast origin, compute the gap between the last available
observation and the target end date. Use a ratio of recent current-year values
to their previous-year counterparts (up to 3 latest paired dates, nearest within
3 days) to scale the previous-year target value. The ratio is clipped to [0.25, 4]
to bound the forecast. Branching on gap:
- gap <= 21: blend last and seasonal (0.5/0.5)
- 22 <= gap <= 60: blend seasonal and last (0.7/0.3)
- gap > 60: use seasonal directly (or last if prev_target unavailable)
Final forecast is capped to [0, 4*max(1, last, prev_target, seasonal)].

Applicability: Designed to improve MAE on long-gap origins (161-203 days) where
the parent's fallback discards recent year-over-year level information. The ratio
captures the relative scale change between years without requiring a full model.

Deviation: None from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        if target_date in date_to_val:
            return date_to_val[target_date]
        best_val = None
        best_dist = 4  # must be <= 3
        for d in all_dates:
            dist = abs((d - target_date).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = date_to_val[d]
        return best_val

    # Compute gap
    gap = (target_end_date - last_date).days

    # prev_target: value at target_end_date - 364 (nearest within 3 days)
    t364_date = target_end_date - pd.Timedelta(days=364)
    prev_target = get_value(t364_date)

    # Compute ratio_recent: up to 3 latest dates with paired values 364 days earlier
    current_vals = []
    paired_vals = []
    for d in reversed(all_dates):
        if len(current_vals) >= 3:
            break
        paired_date = d - pd.Timedelta(days=364)
        paired_val = get_value(paired_date)
        if paired_val is not None:
            current_vals.append(date_to_val[d])
            paired_vals.append(paired_val)

    if current_vals and paired_vals and sum(paired_vals) > 0:
        ratio_recent = (sum(current_vals) / len(current_vals)) / (
            sum(paired_vals) / len(paired_vals)
        )
    else:
        ratio_recent = 1.0

    # Clip ratio to [0.25, 4]
    ratio_recent = max(0.25, min(4.0, ratio_recent))

    # Compute seasonal
    if prev_target is not None:
        seasonal = prev_target * ratio_recent
    else:
        seasonal = last_val

    # Branch on gap
    if gap <= 21:
        forecast = 0.5 * last_val + 0.5 * seasonal
    elif gap <= 60:
        forecast = 0.7 * seasonal + 0.3 * last_val
    else:
        if prev_target is not None:
            forecast = seasonal
        else:
            forecast = last_val

    # Cap forecast to [0, 4*max(1, last, prev_target if available else 0, seasonal if available else 0)]
    cap_candidates = [1.0, last_val]
    if prev_target is not None:
        cap_candidates.append(prev_target)
    cap_candidates.append(seasonal)
    cap = 4.0 * max(cap_candidates)
    forecast = max(0.0, min(forecast, cap))

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```
