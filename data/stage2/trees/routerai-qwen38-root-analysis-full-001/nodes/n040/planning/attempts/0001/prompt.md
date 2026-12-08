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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 7181.128, "summary": "The seasonal shape (relative weekly pattern within the year) is stable across years, but the overall level varies. By estimating seasonal indices from all available data and multiplying by an indepe | Multiplicative Seasonal Index with Level Estimation for weekly US influenza\nhospital admissions forecasting.\n\nMechanism:\n  1. Compute seasonal indices via ratio-to-centered-moving-average, grouped\n "}, {"node_id": "n008", "status": "PASS", "mae": 9213.828571428572, "summary": "The weekly flu admission pattern is sufficiently stable year-over-year that the observation from 52 weeks before target_end_date is a strong predictor. This avoids the noise introduced by ratio-to-c | Seasonal Naive (52-week lag) forecaster for weekly US influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json. Parse target_end_date.\n  2. Compute target_52w = target_end_date"}, {"node_id": "n019", "status": "PASS", "mae": 5509.992021813618, "summary": "A 52-week seasonal point becomes less reliable as the calendar gap from the last observation grows; blending it toward persistence with weight 14/(14+lag) should reduce MAE, especially for the seven | Lag-decayed persistence and seasonal blend for weekly US influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json. Parse target_end_date.\n  2. If history is empty, write predic"}, {"node_id": "n040", "status": "PASS", "mae": 5552.4867062107805, "summary": "Multiplying the last observation by the ratio of seasonal values at target-time vs last-observation-time captures the direction and acceleration of the flu season. For short-lag origins where flu is | Seasonal ratio trajectory for weekly US influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json. Parse target_end_date.\n  2. If history is empty, write prediction 0.\n  3. Comp"}]
```

# Selected parent result

```json
{"mae": 5552.4867062107805, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal ratio trajectory for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute last_date, last_val from the final row.
  4. Compute t52_target = target_end_date - 364 days; find nearest observation within 14 days → y52_target.
  5. Compute t52_last = last_date - 364 days; find nearest observation within 14 days → y52_last.
  6. Fallback: if y52_last < 100 or either seasonal point is unavailable, fall back to
     parent's blend: weight = 14/(14+lag), pred = (1-w)*last_val + w*y52_target.
  7. Otherwise compute ratio = y52_target / y52_last; pred = last_val * ratio.
  8. Clamp pred to [0, 50000].
  9. Write prediction to ./working/prediction.json.

Rationale: Multiplying the last observation by the ratio of seasonal values at
target-time vs last-observation-time captures the direction and acceleration of
the flu season. For short-lag origins where flu is rising (ratio > 1), this yields
a higher and more accurate prediction than the parent's linear blend. The ratio
mechanism naturally amplifies when the season is accelerating and dampens when
declining, which is more informative than a fixed-weight linear blend for the
28 short-lag validation origins.
"""

import json
import os
import math
import pandas as pd


def find_nearest_value(dates, values, target_date, max_days=14):
    """Find the value of the observation nearest to target_date within max_days."""
    n = len(dates)
    if n == 0:
        return None
    idx = dates.get_indexer([target_date], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_date).days)
        if diff_days <= max_days:
            return float(values[idx])
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)

    last_date = dates[-1]
    last_val = float(values[-1])

    # Step 4: Find seasonal value at target time (52 weeks before target_end_date)
    t52_target = target_end_date - pd.Timedelta(days=364)
    y52_target = find_nearest_value(dates, values, t52_target, max_days=14)

    # Step 5: Find seasonal value at last observation time (52 weeks before last_date)
    t52_last = last_date - pd.Timedelta(days=364)
    y52_last = find_nearest_value(dates, values, t52_last, max_days=14)

    # Compute lag_days for fallback
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, lag_days)

    # Step 6: Check if we can use the ratio mechanism
    use_ratio = y52_target is not None and y52_last is not None and y52_last >= 100.0

    if use_ratio:
        # Step 7: Seasonal ratio trajectory
        ratio = y52_target / y52_last
        pred = last_val * ratio
    else:
        # Fallback: parent's lag-decayed blend
        if y52_target is None:
            y52_target = last_val
        weight = 14.0 / (14.0 + lag_days)
        pred = (1.0 - weight) * last_val + weight * y52_target

    # Step 8: Clamp
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0
    if pred > 50000.0:
        pred = 50000.0

    # Step 9: Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


if __name__ == "__main__":
    main()
```
